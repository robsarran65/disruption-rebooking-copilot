"""The recovery graph's nodes, and the wiring that connects them.

Every node is a pure ``(state, deps) -> patch`` function. None of them writes
an audit event: the runtime does that after each step, so logging cannot be
skipped by forgetting a line.

Where the LLM is and is not used:

* ``assess_disruption`` - deterministic core (misconnect maths, entitlements,
  priority). The model contributes a narrative paragraph only.
* ``draft_messages`` / ``repair_messages`` - the model writes passenger copy
  from a pre-redacted fact pack.

Everything else is arithmetic. No number the model produces ever reaches a
decision.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..config import Settings
from ..llm import LLMProvider, NarrativeOutput, TaskName
from ..models import PlanStatus, RiskLevel
from ..services import governance as gov
from ..services.disruption_engine import assess_booking
from ..services.messaging_agent import (
    build_fact_pack,
    channels_for,
)
from ..services.messaging_agent import (
    draft_messages as draft_messages_service,
)
from ..services.rebooking_planner import rank_options
from ..store import Store
from .graph import END, START, Graph
from .state import RecoveryState

# Node names, also used as the audit ``node`` field.
LOAD_CONTEXT = "load_context"
ASSESS_DISRUPTION = "assess_disruption"
GENERATE_OPTIONS = "generate_options"
RANK_OPTIONS = "rank_options"
DRAFT_MESSAGES = "draft_messages"
COMPLIANCE_CHECK = "compliance_check"
REPAIR_MESSAGES = "repair_messages"
ESCALATE_TO_HUMAN = "escalate_to_human"
FINALIZE = "finalize"
HUMAN_APPROVAL_GATE = "human_approval_gate"
TERMINAL_ERROR = "terminal_error"


@dataclass
class Deps:
    """Everything the nodes need from the outside world."""

    store: Store
    provider: LLMProvider
    settings: Settings
    weights: dict[str, float] | None = None
    inventory: dict[str, Any] | None = None


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------


def load_context(state: RecoveryState, deps: Deps) -> dict:
    store = deps.store
    disruption = store.disruption(state.disruption_id)
    booking = store.booking(state.booking_id)
    passengers = store.passengers_for(booking)

    if all(segment.flight_id != disruption.flight_id for segment in booking.segments):
        return {
            "errors": [
                f"{booking.booking_id} is not travelling on {disruption.flight_id}",
            ],
            "_summary": "booking not affected by this disruption",
        }

    return {
        "disruption": disruption,
        "booking": booking,
        "passengers": passengers,
        "flights_index": {s.flight_id: store.flight(s.flight_id) for s in booking.segments},
        "provider_name": deps.provider.name,
        "model_name": deps.provider.model_id,
        "_summary": f"{booking.record_locator}, {booking.party_size} pax, "
        f"{booking.origin}-{booking.final_destination}",
    }


def assess_disruption(state: RecoveryState, deps: Deps) -> dict:
    """Deterministic impact assessment, plus an LLM narrative on top."""
    assert state.disruption and state.booking
    assessment = assess_booking(deps.store, state.disruption, state.booking, state.now)

    narrative_context = {
        "original_flight": {
            "number": f"{deps.store.flight(state.disruption.flight_id).carrier}"
            f"{deps.store.flight(state.disruption.flight_id).flight_number}",
            "origin": deps.store.flight(state.disruption.flight_id).origin,
            "destination": deps.store.flight(state.disruption.flight_id).destination,
        },
        "disruption": {
            "type": state.disruption.type.value,
            "cause": state.disruption.cause.value,
            "carrier_controllable": state.disruption.is_carrier_controllable,
        },
        "party_size": assessment.party_size,
        "missed_connection": assessment.missed_connection,
        "special_handling": [n.value for n in assessment.special_handling],
        "entitlements": {
            "regime": assessment.entitlements.regime,
            "cash_compensation_usd": assessment.entitlements.cash_compensation_usd,
            "items": assessment.entitlements.duty_of_care,
        },
    }

    degraded = state.degraded
    try:
        result = deps.provider.run(
            TaskName.ASSESS_NARRATIVE, narrative_context, NarrativeOutput
        )
        narrative: NarrativeOutput = result.parsed  # type: ignore[assignment]
        assessment = assessment.model_copy(
            update={
                "situation_summary": narrative.situation_summary,
                "notes": [*assessment.notes, *narrative.key_risks],
            }
        )
        degraded = degraded or result.degraded
    except Exception as exc:  # noqa: BLE001 - narrative is cosmetic, never fatal
        assessment = assessment.model_copy(
            update={
                "situation_summary": (
                    f"{assessment.party_size} passenger(s) displaced by "
                    f"{state.disruption.type.value.lower()} of "
                    f"{state.disruption.flight_id}."
                )
            }
        )
        degraded = True
        return {
            "assessment": assessment,
            "degraded": degraded,
            "errors": [*state.errors, f"narrative unavailable: {exc}"],
            "_summary": "assessed (narrative degraded)",
        }

    return {
        "assessment": assessment,
        "degraded": degraded,
        "_summary": f"priority {assessment.priority_score}, "
        f"{len(assessment.special_handling)} special-handling flag(s)",
    }


def generate_options(state: RecoveryState, deps: Deps) -> dict:
    """Search inventory. Gating and scoring happen in rank_options."""
    assert state.disruption and state.booking and state.assessment
    feasible, infeasible, _ = rank_options(
        deps.store,
        state.disruption,
        state.booking,
        state.assessment,
        state.now,
        deps.weights,
        deps.inventory,
    )
    return {
        "candidate_options": [*feasible, *infeasible],
        "_summary": f"{len(feasible)} feasible, {len(infeasible)} rejected",
    }


def rank_options_node(state: RecoveryState, deps: Deps) -> dict:
    assert state.disruption and state.booking and state.assessment
    feasible, infeasible, conf = rank_options(
        deps.store,
        state.disruption,
        state.booking,
        state.assessment,
        state.now,
        deps.weights,
        deps.inventory,
    )
    recommended = feasible[0] if feasible else None
    return {
        "ranked_options": feasible,
        "infeasible_options": infeasible,
        "recommended_option_id": recommended.option_id if recommended else None,
        "effective_entitlements": (
            recommended.entitlements
            if recommended and recommended.entitlements
            else state.assessment.entitlements
        ),
        "confidence": conf,
        "_summary": (
            f"recommend {recommended.option_id} at {recommended.score} "
            f"(confidence {conf})"
            if recommended
            else "no feasible option"
        ),
    }


def draft_messages(state: RecoveryState, deps: Deps) -> dict:
    assert state.booking and state.disruption and state.assessment
    channels = channels_for(deps.store, state.booking)
    fact_pack = build_fact_pack(
        store=deps.store,
        disruption=state.disruption,
        booking=state.booking,
        option=state.recommended_option,
        entitlements=state.assessment.entitlements,
        channels=channels,
        now=state.now,
        missed_connection=state.assessment.missed_connection,
        special_handling=[n.value for n in state.assessment.special_handling],
    )
    messages, result = draft_messages_service(
        provider=deps.provider,
        plan_id=state.run_id,
        fact_pack=fact_pack,
        now=state.now,
    )
    return {
        "fact_pack": fact_pack,
        "messages": messages,
        "degraded": state.degraded or result.degraded,
        "provider_name": result.provider,
        "model_name": result.model,
        "_summary": f"{len(messages)} message(s) across {[c.value for c in channels]}",
    }


def _allowed_facts(fact_pack: dict[str, Any]) -> set[str]:
    """Everything the model was permitted to mention, for the grounding check."""
    facts: set[str] = set()
    original = fact_pack.get("original_flight", {})
    facts |= {
        str(original.get("number", "")),
        str(original.get("origin", "")),
        str(original.get("destination", "")),
    }
    for leg in (fact_pack.get("new_itinerary") or {}).get("legs", []):
        facts |= {str(leg["number"]), str(leg["origin"]), str(leg["destination"])}
        for key in ("departure_utc", "arrival_utc"):
            facts.add(datetime.fromisoformat(leg[key]).strftime("%H:%M"))
    if original.get("scheduled_departure_utc"):
        facts.add(
            datetime.fromisoformat(original["scheduled_departure_utc"]).strftime("%H:%M")
        )
    facts.discard("")
    return facts


def compliance_check(state: RecoveryState, deps: Deps) -> dict:
    assert state.booking and state.disruption and state.assessment
    entitlements = state.effective_entitlements or state.assessment.entitlements
    checks = gov.run_guardrails(
        policy=deps.store.policy,
        messages=state.messages,
        entitlements=entitlements,
        allowed_facts=_allowed_facts(state.fact_pack),
        is_carrier_controllable=state.disruption.is_carrier_controllable,
        expected_language=str(state.fact_pack.get("language", "en")),
    )
    reasons = gov.escalation_reasons(
        thresholds=deps.settings.thresholds,
        booking=state.booking,
        passengers=state.passengers,
        option=state.recommended_option,
        entitlements=entitlements,
        confidence=state.confidence,
        checks=checks,
        degraded=state.degraded,
    )
    verdict = gov.build_verdict(
        plan_id=state.run_id,
        policy_version=deps.store.policy_version,
        thresholds=deps.settings.thresholds,
        checks=checks,
        reasons=reasons,
        confidence=state.confidence,
        option=state.recommended_option,
        entitlements=entitlements,
        now=state.now,
    )
    blocking = len(verdict.blocking_failures)
    return {
        "governance": verdict,
        "_summary": f"risk {verdict.risk_level.value}, {blocking} blocking, "
        f"{len(reasons)} escalation reason(s)",
    }


def repair_messages(state: RecoveryState, deps: Deps) -> dict:
    """Re-draft with the violations appended. Reachable at most once."""
    assert state.governance
    violations = [
        f"{c.name}: {c.detail} {c.evidence}" for c in state.governance.blocking_failures
    ]
    messages, result = draft_messages_service(
        provider=deps.provider,
        plan_id=state.run_id,
        fact_pack=state.fact_pack,
        now=state.now,
        violations=violations,
    )
    return {
        "messages": messages,
        "repair_attempts": state.repair_attempts + 1,
        "degraded": state.degraded or result.degraded,
        "_summary": f"redrafted against {len(violations)} violation(s)",
    }


def escalate_to_human(state: RecoveryState, deps: Deps) -> dict:
    reasons = state.governance.escalation_reasons if state.governance else []
    if not reasons:
        reasons = ["Escalated before compliance evaluation."]
    verdict = state.governance
    if verdict is not None:
        verdict = verdict.model_copy(
            update={
                "auto_escalate": True,
                "risk_level": RiskLevel.HIGH,
                "escalation_reasons": reasons,
            }
        )
    return {
        "governance": verdict,
        "status": PlanStatus.AUTO_ESCALATED,
        "_summary": f"escalated: {reasons[0] if reasons else 'unspecified'}",
    }


def finalize(state: RecoveryState, deps: Deps) -> dict:
    if state.errors and state.status is not PlanStatus.AUTO_ESCALATED:
        return {"status": PlanStatus.DRAFT, "_summary": f"{len(state.errors)} error(s)"}
    return {"_summary": "plan assembled"}


def human_approval_gate(state: RecoveryState, deps: Deps) -> dict:
    """Terminal node. The run *ends* here rather than blocking.

    A stateless HTTP service cannot hold a thread open waiting for a duty
    manager, so approval is not a node that waits - it is a separate
    ``POST /api/plans/{id}/decision`` call that validates the state transition
    and appends its own audit events. Under LangGraph this node becomes
    ``interrupt_before=["human_approval_gate"]`` with a checkpointer, and the
    decision endpoint resumes the checkpoint instead of mutating the plan.
    """
    if state.status is PlanStatus.AUTO_ESCALATED:
        return {"_summary": "awaiting senior approval"}
    return {"status": PlanStatus.PENDING_APPROVAL, "_summary": "awaiting approval"}


def terminal_error(state: RecoveryState, deps: Deps) -> dict:
    return {
        "status": PlanStatus.DRAFT,
        "_summary": state.errors[0] if state.errors else "unknown error",
    }


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------


def _has_errors(state: RecoveryState) -> bool:
    return bool(state.errors) and state.assessment is None


def _low_confidence_or_no_options(state: RecoveryState) -> bool:
    threshold = 0.55
    return not state.ranked_options or state.confidence < threshold


def _needs_repair(state: RecoveryState) -> bool:
    return bool(
        state.governance and state.governance.blocking_failures and state.repair_attempts == 0
    )


def _still_blocking(state: RecoveryState) -> bool:
    return bool(
        state.governance and state.governance.blocking_failures and state.repair_attempts >= 1
    )


def _escalating(state: RecoveryState) -> bool:
    return bool(state.governance and state.governance.auto_escalate)


def build_graph(confidence_min: float = 0.55) -> Graph:
    def low_confidence(state: RecoveryState) -> bool:
        return not state.ranked_options or state.confidence < confidence_min

    graph = Graph()
    graph.add_node(LOAD_CONTEXT, load_context)
    graph.add_node(ASSESS_DISRUPTION, assess_disruption)
    graph.add_node(GENERATE_OPTIONS, generate_options)
    graph.add_node(RANK_OPTIONS, rank_options_node)
    graph.add_node(DRAFT_MESSAGES, draft_messages)
    graph.add_node(COMPLIANCE_CHECK, compliance_check)
    graph.add_node(REPAIR_MESSAGES, repair_messages)
    graph.add_node(ESCALATE_TO_HUMAN, escalate_to_human)
    graph.add_node(FINALIZE, finalize)
    graph.add_node(HUMAN_APPROVAL_GATE, human_approval_gate)
    graph.add_node(TERMINAL_ERROR, terminal_error)

    graph.add_edge(START, LOAD_CONTEXT)
    graph.add_edge(LOAD_CONTEXT, TERMINAL_ERROR, _has_errors, "load failed")
    graph.add_edge(LOAD_CONTEXT, ASSESS_DISRUPTION)
    graph.add_edge(ASSESS_DISRUPTION, GENERATE_OPTIONS)
    graph.add_edge(GENERATE_OPTIONS, RANK_OPTIONS)
    graph.add_edge(RANK_OPTIONS, ESCALATE_TO_HUMAN, low_confidence, "low confidence")
    graph.add_edge(RANK_OPTIONS, DRAFT_MESSAGES)
    graph.add_edge(DRAFT_MESSAGES, COMPLIANCE_CHECK)
    graph.add_edge(COMPLIANCE_CHECK, REPAIR_MESSAGES, _needs_repair, "blocking violation")
    graph.add_edge(COMPLIANCE_CHECK, ESCALATE_TO_HUMAN, _still_blocking, "repair failed")
    graph.add_edge(COMPLIANCE_CHECK, ESCALATE_TO_HUMAN, _escalating, "escalation rule")
    graph.add_edge(COMPLIANCE_CHECK, FINALIZE)
    graph.add_edge(REPAIR_MESSAGES, COMPLIANCE_CHECK)
    graph.add_edge(ESCALATE_TO_HUMAN, FINALIZE)
    graph.add_edge(FINALIZE, HUMAN_APPROVAL_GATE)
    graph.add_edge(HUMAN_APPROVAL_GATE, END)
    graph.add_edge(TERMINAL_ERROR, END)

    graph.validate()
    return graph


def new_run_id() -> str:
    return f"PLAN-{uuid.uuid4().hex[:12]}"
