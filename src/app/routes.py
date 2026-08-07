"""HTTP surface.

Thin by design: every endpoint resolves ids, calls a service or the agent
runner, and serialises the result. No decision logic lives here.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from .agent import DecisionError, apply_decision, get_graph, run_batch, run_recovery
from .audit import get_audit_log, redact
from .config import (
    PRIORITY_WEIGHTS,
    SCORING_CAPS,
    SCORING_WEIGHTS,
    SPECIAL_NEED_URGENCY,
    TIER_WEIGHT,
    get_settings,
)
from .llm import get_provider, provider_mode
from .models import (
    BatchPlanRequest,
    DecisionRequest,
    PlanRequest,
    RegenerateRequest,
)
from .services.disruption_engine import assess_disruption, disruption_totals
from .store import NotFound, get_store, reset_store

router = APIRouter()
_STARTED_AT = time.time()

#: The scenarios are authored around a fixed moment so the demo is
#: reproducible; a live deployment would simply use ``datetime.now``.
DEMO_CLOCK = datetime(2026, 8, 8, 19, 30, tzinfo=UTC)


def _now() -> datetime:
    return DEMO_CLOCK


def _not_found(exc: NotFound) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


# --------------------------------------------------------------------------
# Meta
# --------------------------------------------------------------------------


@router.get("/health", tags=["meta"])
def health() -> dict[str, Any]:
    settings = get_settings()
    provider = get_provider(settings)
    store = get_store()
    return {
        "status": "ok",
        "provider": provider_mode(provider),
        "model": provider.model_id,
        "uptime_s": round(time.time() - _STARTED_AT, 1),
        "audit_events": len(get_audit_log()),
        "data_counts": store.counts(),
    }


@router.get("/config", tags=["meta"])
def config() -> dict[str, Any]:
    """Publish the weights and thresholds that produce every score.

    Nothing about the decision function is hidden from the person reviewing
    its output - and ``POST /disruptions/{id}/plan`` accepts a ``weights``
    override so a reviewer can re-weight live and watch the ranking move.
    """
    settings = get_settings()
    store = get_store()
    return {
        "provider": provider_mode(get_provider(settings)),
        "model": settings.anthropic_model,
        "policy_version": store.policy_version,
        "policy_disclaimer": store.policy.get("disclaimer", ""),
        "scoring_weights": SCORING_WEIGHTS,
        "scoring_caps": SCORING_CAPS,
        "priority_weights": PRIORITY_WEIGHTS,
        "tier_weight": TIER_WEIGHT,
        "special_need_urgency": SPECIAL_NEED_URGENCY,
        "thresholds": settings.thresholds,
        "guardrails": [
            "no_unapproved_promises",
            "entitlements_match_policy",
            "flight_facts_grounded",
            "no_pii_leak",
            "channel_limits",
            "tone_and_language",
            "no_legal_advice",
            "readability",
        ],
    }


@router.get("/graph", tags=["meta"])
def graph() -> dict[str, Any]:
    return get_graph().describe()


# --------------------------------------------------------------------------
# Reference data
# --------------------------------------------------------------------------


@router.get("/disruptions", tags=["data"])
def list_disruptions() -> list[dict[str, Any]]:
    store = get_store()
    out: list[dict[str, Any]] = []
    for disruption in store.disruptions.values():
        flight = store.flight(disruption.flight_id)
        bookings = store.bookings_for_disruption(disruption)
        out.append(
            {
                **disruption.model_dump(mode="json"),
                "flight": {
                    "number": f"{flight.carrier}{flight.flight_number}",
                    "origin": flight.origin,
                    "destination": flight.destination,
                    "scheduled_departure": flight.scheduled_departure.isoformat(),
                    "aircraft_type": flight.aircraft_type,
                },
                "bookings_affected": len(bookings),
                "passengers_affected": sum(b.party_size for b in bookings),
            }
        )
    return sorted(out, key=lambda d: d["disruption_id"])


@router.get("/disruptions/{disruption_id}", tags=["data"])
def get_disruption(disruption_id: str) -> dict[str, Any]:
    store = get_store()
    try:
        disruption = store.disruption(disruption_id)
        flight = store.flight(disruption.flight_id)
    except NotFound as exc:
        raise _not_found(exc) from exc
    return {
        "disruption": disruption.model_dump(mode="json"),
        "flight": flight.model_dump(mode="json"),
    }


@router.get("/disruptions/{disruption_id}/impact", tags=["data"])
def get_impact(disruption_id: str) -> dict[str, Any]:
    """Deterministic impact assessment only - no LLM, so this is fast."""
    store = get_store()
    try:
        disruption = store.disruption(disruption_id)
    except NotFound as exc:
        raise _not_found(exc) from exc

    assessments = assess_disruption(store, disruption, _now())
    enriched: list[dict[str, Any]] = []
    for assessment in assessments:
        booking = store.booking(assessment.booking_id)
        passengers = store.passengers_for(booking)
        enriched.append(
            {
                **assessment.model_dump(mode="json"),
                "record_locator": booking.record_locator,
                "cabin": booking.cabin.value,
                "fare_brand": booking.fare_brand.value,
                "jurisdiction": booking.jurisdiction,
                "origin": booking.origin,
                "final_destination": booking.final_destination,
                "passengers": [
                    {
                        "passenger_id": p.passenger_id,
                        "name": p.full_name,
                        "loyalty_tier": p.loyalty_tier.value,
                        "special_needs": [n.value for n in p.special_needs],
                        "is_unaccompanied_minor": p.is_unaccompanied_minor,
                        "preferred_language": p.preferred_language,
                    }
                    for p in passengers
                ],
            }
        )

    return {
        "disruption": disruption.model_dump(mode="json"),
        "affected": enriched,
        "totals": disruption_totals(assessments),
    }


@router.get("/flights", tags=["data"])
def list_flights(
    origin: str | None = None,
    destination: str | None = None,
    after: str | None = None,
    carrier: str | None = None,
) -> list[dict[str, Any]]:
    store = get_store()
    found = store.search_flights(origin, destination, after, carrier)
    return [f.model_dump(mode="json") for f in found]


@router.get("/bookings/{booking_id}", tags=["data"])
def get_booking(booking_id: str, reveal: bool = False) -> dict[str, Any]:
    """Booking detail. Personal data is masked unless ``reveal=true``."""
    store = get_store()
    try:
        booking = store.booking(booking_id)
    except NotFound as exc:
        raise _not_found(exc) from exc

    passengers = [p.model_dump(mode="json") for p in store.passengers_for(booking)]
    payload = {
        "booking": booking.model_dump(mode="json"),
        "passengers": passengers if reveal else redact(passengers),
    }
    return payload


# --------------------------------------------------------------------------
# The agent
# --------------------------------------------------------------------------


@router.post("/disruptions/{disruption_id}/plan", tags=["agent"])
def create_plan(disruption_id: str, body: PlanRequest) -> dict[str, Any]:
    """Run the full recovery graph for one booking."""
    store = get_store()
    try:
        store.disruption(disruption_id)
        store.booking(body.booking_id)
    except NotFound as exc:
        raise _not_found(exc) from exc

    weights = body.weights
    if weights:
        total = sum(weights.values())
        if total <= 0:
            raise HTTPException(status_code=422, detail="weights must sum to a positive value")
        weights = {k: v / total for k, v in weights.items()}
        missing = set(SCORING_WEIGHTS) - set(weights)
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"weights override must include every factor; missing {sorted(missing)}",
            )

    plan = run_recovery(
        disruption_id=disruption_id,
        booking_id=body.booking_id,
        now=_now(),
        weights=weights,
        force_offline=body.force_offline,
    )
    return plan.model_dump(mode="json")


@router.post("/disruptions/{disruption_id}/plan/batch", tags=["agent"])
def create_batch(disruption_id: str, body: BatchPlanRequest) -> dict[str, Any]:
    """Recover the top-N affected bookings against one shared seat ledger."""
    store = get_store()
    try:
        store.disruption(disruption_id)
    except NotFound as exc:
        raise _not_found(exc) from exc

    result = run_batch(
        disruption_id=disruption_id,
        limit=body.limit,
        now=_now(),
        force_offline=body.force_offline,
    )
    return {
        "plans": [p.model_dump(mode="json") for p in result["plans"]],
        "summary": result["summary"],
    }


@router.get("/plans", tags=["agent"])
def list_plans(disruption_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    store = get_store()
    return [
        {
            "plan_id": p.plan_id,
            "disruption_id": p.disruption_id,
            "booking_id": p.booking_id,
            "status": p.status.value,
            "confidence": p.confidence,
            "risk_level": p.governance.risk_level.value if p.governance else None,
            "recommended_option_id": p.recommended_option_id,
            "created_at": p.created_at.isoformat(),
            "degraded": p.degraded,
        }
        for p in store.list_plans(disruption_id, status)
    ]


@router.get("/plans/{plan_id}", tags=["agent"])
def get_plan(plan_id: str) -> dict[str, Any]:
    try:
        return get_store().plan(plan_id).model_dump(mode="json")
    except NotFound as exc:
        raise _not_found(exc) from exc


@router.post("/plans/{plan_id}/decision", tags=["governance"])
def decide(plan_id: str, body: DecisionRequest) -> dict[str, Any]:
    """The human-in-the-loop gate. Nothing is actionable until this is called."""
    try:
        plan = apply_decision(
            plan_id=plan_id,
            decision=body.decision,
            approver_id=body.approver_id,
            approver_role=body.approver_role,
            reason=body.reason,
            edited_message_body=body.edited_message_body,
            now=_now(),
        )
    except NotFound as exc:
        raise _not_found(exc) from exc
    except DecisionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "plan": plan.model_dump(mode="json"),
        "decision": plan.decision.model_dump(mode="json") if plan.decision else None,
    }


@router.post("/plans/{plan_id}/messages/regenerate", tags=["agent"])
def regenerate(plan_id: str, body: RegenerateRequest) -> dict[str, Any]:
    """Re-run drafting and compliance for a single channel."""
    from .services.messaging_agent import build_fact_pack, draft_messages

    store = get_store()
    try:
        plan = store.plan(plan_id)
        booking = store.booking(plan.booking_id)
        disruption = store.disruption(plan.disruption_id)
    except NotFound as exc:
        raise _not_found(exc) from exc

    provider = get_provider(get_settings())
    fact_pack = build_fact_pack(
        store=store,
        disruption=disruption,
        booking=booking,
        option=plan.recommended_option,
        entitlements=plan.assessment.entitlements,
        channels=[body.channel],
        now=_now(),
        missed_connection=plan.assessment.missed_connection,
        special_handling=[n.value for n in plan.assessment.special_handling],
    )
    fresh, _ = draft_messages(
        provider=provider, plan_id=plan_id, fact_pack=fact_pack, now=_now()
    )
    kept = [m for m in plan.messages if m.channel is not body.channel]
    updated = plan.model_copy(update={"messages": [*kept, *fresh]})
    store.save_plan(updated)
    return {"messages": [m.model_dump(mode="json") for m in updated.messages]}


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------


@router.get("/audit", tags=["governance"])
def audit_trail(
    plan_id: str | None = None,
    disruption_id: str | None = None,
    limit: int = Query(default=200, ge=1, le=2000),
) -> list[dict[str, Any]]:
    return [
        e.model_dump(mode="json")
        for e in get_audit_log().entries(plan_id=plan_id, disruption_id=disruption_id, limit=limit)
    ]


@router.get("/audit/verify", tags=["governance"])
def audit_verify() -> dict[str, Any]:
    """Re-read the persisted trail and re-derive every hash.

    Edit one line of ``audit.log.jsonl`` and this reports the sequence where
    the trail stops being trustworthy.
    """
    return get_audit_log().verify_persisted().model_dump()


# --------------------------------------------------------------------------
# Demo control
# --------------------------------------------------------------------------


@router.post("/reset", tags=["meta"])
def reset() -> dict[str, Any]:
    """Reload seed data and drop generated plans. The audit trail is kept."""
    store = reset_store()
    return {"ok": True, "reloaded": store.counts()}
