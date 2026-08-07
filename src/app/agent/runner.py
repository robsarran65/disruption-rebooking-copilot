"""Drives the graph and assembles a RecoveryPlan.

Also the single place where the audit hook is installed - the runtime calls it
after every node, which is what makes "every decision is logged" a structural
property rather than a convention.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ..audit import AuditLog, get_audit_log
from ..config import Settings, get_settings
from ..llm import LLMProvider, get_provider
from ..models import (
    ApprovalDecision,
    CabinClass,
    NodeTrace,
    PlanStatus,
    RecoveryPlan,
)
from ..store import Store, get_store
from .graph import Graph
from .nodes import Deps, build_graph, new_run_id
from .state import RecoveryState

_GRAPH: Graph | None = None


def get_graph(settings: Settings | None = None) -> Graph:
    global _GRAPH
    if _GRAPH is None:
        settings = settings or get_settings()
        _GRAPH = build_graph(confidence_min=settings.thresholds["CONFIDENCE_MIN"])
    return _GRAPH


def _audit_hook(
    audit: AuditLog,
    state_disruption_id: str,
    state_booking_id: str,
    run_id: str,
):
    def hook(node: str, state: RecoveryState, trace: NodeTrace) -> str:
        event = audit.append(
            node=node,
            action=trace.outcome,
            actor="system:agent",
            plan_id=run_id,
            disruption_id=state_disruption_id,
            booking_id=state_booking_id,
            provider=(
                state.provider_name
                if state.provider_name in {"anthropic", "offline"}
                else "none"
            ),
            model_used=state.model_name,
            latency_ms=trace.latency_ms,
            confidence=state.confidence or None,
            inputs={"node": node, "status": state.status.value},
            outputs={"summary": trace.summary, "next_node": trace.next_node},
            timestamp=trace.started_at,
        )
        return event.event_id

    return hook


def run_recovery(
    *,
    disruption_id: str,
    booking_id: str,
    store: Store | None = None,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
    audit: AuditLog | None = None,
    now: datetime | None = None,
    weights: dict[str, float] | None = None,
    inventory: dict[str, dict[CabinClass, int]] | None = None,
    force_offline: bool = False,
) -> RecoveryPlan:
    store = store or get_store()
    settings = settings or get_settings()
    provider = provider or get_provider(settings, force_offline=force_offline)
    audit = audit or get_audit_log()
    now = now or datetime.now(UTC)

    run_id = new_run_id()
    state = RecoveryState(
        run_id=run_id,
        now=now,
        disruption_id=disruption_id,
        booking_id=booking_id,
        provider_name=provider.name,
        model_name=provider.model_id,
    )
    deps = Deps(store=store, provider=provider, settings=settings, weights=weights,
                inventory=inventory)

    graph = get_graph(settings)
    final = graph.run(
        state,
        deps,
        on_step=_audit_hook(audit, disruption_id, booking_id, run_id),
    )

    return _to_plan(final, store)


def _to_plan(state: RecoveryState, store: Store) -> RecoveryPlan:
    assert state.assessment is not None or state.errors

    assessment = state.assessment
    if assessment is None:
        # load_context failed - synthesise a minimal plan carrying the error
        # rather than raising, so the caller still gets a trace and an audit id.
        from ..models import Entitlements, ImpactAssessment

        booking = store.bookings.get(state.booking_id)
        assessment = ImpactAssessment(
            booking_id=state.booking_id,
            passenger_ids=list(booking.passenger_ids) if booking else [],
            party_size=booking.party_size if booking else 0,
            original_arrival=booking.original_arrival if booking else state.now,
            entitlements=Entitlements(
                regime="NONE",
                distance_band="NA",
                policy_version=store.policy_version,
            ),
            situation_summary="; ".join(state.errors) or "assessment unavailable",
        )

    plan = RecoveryPlan(
        plan_id=state.run_id,
        disruption_id=state.disruption_id,
        booking_id=state.booking_id,
        created_at=state.now,
        assessment=assessment,
        options=state.ranked_options,
        infeasible_options=state.infeasible_options,
        recommended_option_id=state.recommended_option_id,
        confidence=state.confidence,
        messages=state.messages,
        governance=state.governance,
        status=state.status,
        provider="anthropic" if state.provider_name == "anthropic" else "offline",
        model_used=state.model_name,
        degraded=state.degraded,
        total_latency_ms=sum(t.latency_ms for t in state.trace),
        trace=state.trace,
        audit_event_ids=state.audit_event_ids,
    )
    return store.save_plan(plan)


# --------------------------------------------------------------------------
# Human-in-the-loop
# --------------------------------------------------------------------------


class DecisionError(RuntimeError):
    """Invalid state transition. Mapped to HTTP 409."""


def apply_decision(
    *,
    plan_id: str,
    decision: str,
    approver_id: str,
    approver_role: str,
    reason: str | None = None,
    edited_message_body: str | None = None,
    store: Store | None = None,
    audit: AuditLog | None = None,
    settings: Settings | None = None,
    now: datetime | None = None,
) -> RecoveryPlan:
    """Record a human decision and transition the plan.

    Deliberately *not* a graph node - see ``nodes.human_approval_gate``. An
    edited message body is re-run through the guardrails before it is
    accepted, so a human override cannot bypass the compliance layer either.
    """
    import uuid

    from ..services import governance as gov
    from ..services.messaging_agent import build_fact_pack
    from .nodes import _allowed_facts

    store = store or get_store()
    audit = audit or get_audit_log()
    settings = settings or get_settings()
    now = now or datetime.now(UTC)

    plan = store.plan(plan_id)

    if plan.status not in (PlanStatus.PENDING_APPROVAL, PlanStatus.AUTO_ESCALATED):
        raise DecisionError(
            f"plan {plan_id} is {plan.status.value}; only PENDING_APPROVAL or "
            "AUTO_ESCALATED plans can be decided"
        )
    if decision in {"REJECT", "REQUEST_CHANGES"} and not reason:
        raise ValueError(f"{decision} requires a reason")

    checks = list(plan.governance.checks) if plan.governance else []

    if edited_message_body and plan.messages:
        original = plan.messages[0]
        edited = original.model_copy(
            update={
                "body": edited_message_body,
                "character_count": len(edited_message_body),
                "generated_by": f"human:{approver_id}",
            }
        )
        entitlements = (
            plan.recommended_option.entitlements
            if plan.recommended_option and plan.recommended_option.entitlements
            else plan.assessment.entitlements
        )
        # Rebuild the *same* fact pack the drafting node used, so a human who
        # legitimately quotes the cancelled flight number is not flagged for
        # hallucinating it.
        booking = store.booking(plan.booking_id)
        disruption = store.disruption(plan.disruption_id)
        fact_pack = build_fact_pack(
            store=store,
            disruption=disruption,
            booking=booking,
            option=plan.recommended_option,
            entitlements=plan.assessment.entitlements,
            channels=[edited.channel],
            now=now,
            missed_connection=plan.assessment.missed_connection,
            special_handling=[n.value for n in plan.assessment.special_handling],
        )
        recheck = gov.run_guardrails(
            policy=store.policy,
            messages=[edited],
            entitlements=entitlements,
            allowed_facts=_allowed_facts(fact_pack),
            is_carrier_controllable=disruption.is_carrier_controllable,
            expected_language=edited.language,
        )
        blocking = [c for c in recheck if not c.passed and c.severity == "BLOCK"]
        if blocking:
            raise DecisionError(
                "edited message failed compliance: "
                + "; ".join(f"{c.name} {c.evidence}" for c in blocking)
            )
        checks = recheck
        plan = plan.model_copy(update={"messages": [edited, *plan.messages[1:]]})

    status = {
        "APPROVE": PlanStatus.APPROVED,
        "REJECT": PlanStatus.REJECTED,
        "REQUEST_CHANGES": PlanStatus.PENDING_APPROVAL,
    }[decision]

    event = audit.append(
        node="api.decision",
        action=decision.lower(),
        actor=f"user:{approver_id}",
        plan_id=plan_id,
        disruption_id=plan.disruption_id,
        booking_id=plan.booking_id,
        provider="none",
        confidence=plan.confidence,
        inputs={
            "decision": decision,
            "approver_role": approver_role,
            "reason": reason,
            "message_edited": bool(edited_message_body),
        },
        outputs={"resulting_status": status.value},
        timestamp=now,
    )

    approval = ApprovalDecision(
        decision_id=f"DEC-{uuid.uuid4().hex[:10]}",
        plan_id=plan_id,
        decision=decision,  # type: ignore[arg-type]
        approver_id=approver_id,
        approver_role=approver_role,
        reason=reason,
        edited_message_body=edited_message_body,
        decided_at=now,
        resulting_status=status,
        audit_event_id=event.event_id,
    )

    governance = plan.governance
    if governance is not None and checks is not governance.checks:
        governance = governance.model_copy(update={"checks": checks})

    updated = plan.model_copy(
        update={
            "status": status,
            "decision": approval,
            "governance": governance,
            "audit_event_ids": [*plan.audit_event_ids, event.event_id],
        }
    )
    return store.save_plan(updated)


def run_batch(
    *,
    disruption_id: str,
    limit: int = 5,
    store: Store | None = None,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
    audit: AuditLog | None = None,
    now: datetime | None = None,
    force_offline: bool = False,
) -> dict[str, Any]:
    """Recover the top-N affected bookings, sharing one seat-inventory ledger.

    Sharing the ledger is the whole point: booking N+1 is planned against the
    seats booking N just took, so the batch reproduces the contention the
    single-plan endpoint can only hint at.
    """
    from ..services.disruption_engine import assess_disruption as assess_all
    from ..services.disruption_engine import disruption_totals

    store = store or get_store()
    settings = settings or get_settings()
    now = now or datetime.now(UTC)
    disruption = store.disruption(disruption_id)

    assessments = assess_all(store, disruption, now)
    selected = assessments[:limit]
    dropped = len(assessments) - len(selected)

    inventory = store.inventory_snapshot()
    plans: list[RecoveryPlan] = []

    for assessment in selected:
        plan = run_recovery(
            disruption_id=disruption_id,
            booking_id=assessment.booking_id,
            store=store,
            provider=provider,
            settings=settings,
            audit=audit,
            now=now,
            inventory=inventory,
            force_offline=force_offline,
        )
        plans.append(plan)

        option = plan.recommended_option
        if option is not None:
            for segment in option.segments:
                counts = inventory.setdefault(segment.flight_id, {})
                taken = min(option.seats_confirmed, counts.get(segment.cabin, 0))
                counts[segment.cabin] = counts.get(segment.cabin, 0) - taken

    return {
        "plans": plans,
        "summary": {
            **disruption_totals(assessments),
            "planned": len(plans),
            "dropped_by_limit": dropped,
            "escalated": sum(1 for p in plans if p.status is PlanStatus.AUTO_ESCALATED),
            "unrecoverable": sum(1 for p in plans if not p.options),
            "total_cost_usd": round(
                sum(
                    p.recommended_option.estimated_cost_usd
                    for p in plans
                    if p.recommended_option
                ),
                2,
            ),
        },
    }
