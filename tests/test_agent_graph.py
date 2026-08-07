"""Graph runtime, routing, the audit hook, and the LangGraph-shape contract."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.agent import END, START, Graph, GraphError, get_graph, run_recovery
from app.agent.nodes import (
    ASSESS_DISRUPTION,
    COMPLIANCE_CHECK,
    DRAFT_MESSAGES,
    FINALIZE,
    GENERATE_OPTIONS,
    HUMAN_APPROVAL_GATE,
    LOAD_CONTEXT,
    RANK_OPTIONS,
    build_graph,
)
from app.agent.state import RecoveryState
from app.config import MAX_GRAPH_STEPS
from app.models import PlanStatus
from conftest import BKG_DIAMOND, BKG_UMNR, BKG_WCHC, DSR

NOW = datetime(2026, 8, 8, 19, 30, tzinfo=UTC)


# ------------------------------------------------------------- the runtime


def _state() -> RecoveryState:
    return RecoveryState(run_id="R1", now=NOW, disruption_id="D", booking_id="B")


def test_nodes_return_patches_and_never_mutate_state():
    graph = Graph()
    graph.add_node("a", lambda s, d: {"confidence": 0.5})
    graph.add_edge(START, "a")
    graph.add_edge("a", END)

    original = _state()
    final = graph.run(original, None)

    assert final.confidence == 0.5
    assert original.confidence == 0.0, "the input state must not be mutated"


def test_duplicate_node_names_are_rejected():
    graph = Graph()
    graph.add_node("a", lambda s, d: {})
    with pytest.raises(GraphError, match="duplicate node"):
        graph.add_node("a", lambda s, d: {})


def test_unreachable_nodes_are_rejected():
    graph = Graph()
    graph.add_node("a", lambda s, d: {})
    graph.add_node("orphan", lambda s, d: {})
    graph.add_edge(START, "a")
    graph.add_edge("a", END)
    with pytest.raises(GraphError, match="unreachable"):
        graph.validate()


def test_first_matching_condition_wins_and_unconditional_edges_are_the_fallback():
    graph = Graph()
    graph.add_node("a", lambda s, d: {})
    graph.add_node("taken", lambda s, d: {"status": PlanStatus.APPROVED})
    graph.add_node("fallback", lambda s, d: {"status": PlanStatus.REJECTED})
    graph.add_edge(START, "a")
    graph.add_edge("a", "taken", lambda s: s.confidence > 0.5)
    graph.add_edge("a", "fallback")
    graph.add_edge("taken", END)
    graph.add_edge("fallback", END)

    low = graph.run(_state(), None)
    assert low.status is PlanStatus.REJECTED

    high = graph.run(_state().model_copy(update={"confidence": 0.9}), None)
    assert high.status is PlanStatus.APPROVED


def test_a_raising_node_is_captured_and_routed_to_finalize():
    """A node failure must not 500 the API."""
    graph = Graph()
    graph.add_node("boom", lambda s, d: 1 / 0)
    graph.add_node(FINALIZE, lambda s, d: {"_summary": "recovered"})
    graph.add_edge(START, "boom")
    graph.add_edge("boom", FINALIZE)
    graph.add_edge(FINALIZE, END)

    final = graph.run(_state(), None)
    assert any("ZeroDivisionError" in e for e in final.errors)
    assert final.trace[0].outcome == "error"
    assert final.trace[-1].node == FINALIZE


def test_cycle_guard_trips_at_max_steps():
    graph = Graph()
    graph.add_node("loop", lambda s, d: {})
    graph.add_edge(START, "loop")
    graph.add_edge("loop", "loop")

    final = graph.run(_state(), None)
    assert any(str(MAX_GRAPH_STEPS) in e for e in final.errors)
    assert len(final.trace) == MAX_GRAPH_STEPS


def test_the_runtime_emits_one_audit_event_per_node_not_the_nodes():
    """No node can forget to log, because no node does the logging."""
    calls: list[str] = []
    graph = Graph()
    for name in ("a", "b", "c"):
        graph.add_node(name, lambda s, d: {})
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")
    graph.add_edge("c", END)

    def hook(node, state, trace):
        calls.append(node)
        return f"AUD-{node}"

    final = graph.run(_state(), None, on_step=hook)
    assert calls == ["a", "b", "c"]
    assert final.audit_event_ids == ["AUD-a", "AUD-b", "AUD-c"]
    assert len(final.trace) == 3


def test_trace_records_latency_and_the_next_node():
    graph = Graph()
    graph.add_node("a", lambda s, d: {})
    graph.add_node("b", lambda s, d: {})
    graph.add_edge(START, "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", END)

    final = graph.run(_state(), None)
    assert final.trace[0].next_node == "b"
    assert final.trace[1].next_node == END
    assert all(t.latency_ms >= 0 for t in final.trace)


# -------------------------------------------------------- the real graph


def test_the_real_graph_validates_and_names_every_node():
    graph = build_graph()
    for name in (
        LOAD_CONTEXT, ASSESS_DISRUPTION, GENERATE_OPTIONS, RANK_OPTIONS,
        DRAFT_MESSAGES, COMPLIANCE_CHECK, FINALIZE, HUMAN_APPROVAL_GATE,
    ):
        assert name in graph.node_names


def test_mermaid_contains_every_node_and_edge():
    graph = build_graph()
    mermaid = graph.to_mermaid()
    assert mermaid.startswith("flowchart TD")
    for name in graph.node_names:
        assert name in mermaid
    for edge in graph.edges:
        assert edge.source in mermaid and edge.target in mermaid


def test_describe_exposes_conditionality_for_the_ui():
    described = build_graph().describe()
    assert described["nodes"]
    assert any(e["conditional"] for e in described["edges"])
    assert "mermaid" in described


# --------------------------------------------------------------- full runs


def test_happy_path_visits_the_expected_nodes_in_order(store, audit):
    plan = run_recovery(
        disruption_id=DSR, booking_id=BKG_DIAMOND, now=NOW,
        audit=audit, force_offline=True,
    )
    path = [t.node for t in plan.trace]
    assert path[:6] == [
        LOAD_CONTEXT, ASSESS_DISRUPTION, GENERATE_OPTIONS,
        RANK_OPTIONS, DRAFT_MESSAGES, COMPLIANCE_CHECK,
    ]
    assert path[-1] == HUMAN_APPROVAL_GATE
    assert plan.status is PlanStatus.PENDING_APPROVAL


def test_a_run_produces_one_audit_event_per_trace_entry(store, audit):
    plan = run_recovery(
        disruption_id=DSR, booking_id=BKG_DIAMOND, now=NOW,
        audit=audit, force_offline=True,
    )
    assert len(plan.audit_event_ids) == len(plan.trace)
    assert audit.verify().valid is True


def test_escalation_paths_reach_the_gate_as_auto_escalated(store, audit):
    for booking_id in (BKG_UMNR, BKG_WCHC):
        plan = run_recovery(
            disruption_id=DSR, booking_id=booking_id, now=NOW,
            audit=audit, force_offline=True,
        )
        assert plan.status is PlanStatus.AUTO_ESCALATED, booking_id
        assert plan.governance and plan.governance.auto_escalate
        assert plan.governance.escalation_reasons


def test_a_booking_not_on_the_disrupted_flight_short_circuits(store, audit):
    plan = run_recovery(
        disruption_id=DSR, booking_id="BKG-0011", now=NOW,
        audit=audit, force_offline=True,
    )
    assert [t.node for t in plan.trace][-1] == "terminal_error"
    assert plan.options == []
    assert "not travelling on" in plan.assessment.situation_summary


def test_runs_are_reproducible(store, audit):
    a = run_recovery(disruption_id=DSR, booking_id=BKG_DIAMOND, now=NOW,
                     audit=audit, force_offline=True)
    b = run_recovery(disruption_id=DSR, booking_id=BKG_DIAMOND, now=NOW,
                     audit=audit, force_offline=True)
    assert a.confidence == b.confidence
    assert [o.score for o in a.options] == [o.score for o in b.options]
    assert [t.node for t in a.trace] == [t.node for t in b.trace]


def test_plan_records_provider_and_latency(store, audit):
    plan = run_recovery(disruption_id=DSR, booking_id=BKG_DIAMOND, now=NOW,
                        audit=audit, force_offline=True)
    assert plan.provider == "offline"
    assert plan.model_used == "offline-deterministic-v1"
    assert plan.total_latency_ms == sum(t.latency_ms for t in plan.trace)
    assert plan.degraded is False


def test_get_graph_is_memoised():
    assert get_graph() is get_graph()


def test_readme_mermaid_matches_the_code():
    """The README diagram is generated output; it must not drift.

    If this fails, regenerate it:
        python -c "from app.agent import get_graph; print(get_graph().to_mermaid())"
    and paste between the GRAPH:BEGIN / GRAPH:END markers in README.md.
    """
    from pathlib import Path

    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")

    start = text.index("<!-- GRAPH:BEGIN -->")
    end = text.index("<!-- GRAPH:END -->")
    block = text[start:end]

    embedded = block.split("```mermaid", 1)[1].rsplit("```", 1)[0].strip()
    generated = build_graph().to_mermaid().strip()

    assert embedded == generated, (
        "README Mermaid is out of date with Graph.to_mermaid()"
    )
