"""A small, deterministic state-graph runtime.

Why hand-rolled rather than LangGraph
-------------------------------------
Three things this buys that matter more here than the dependency would:

* **Zero transitive dependencies**, which protects the promise that a fresh
  clone runs in under a minute.
* **Deterministic replay** - the run is a sequence of pure ``state -> patch``
  applications with no hidden scheduler.
* **Audit events emitted by the runtime, not by the nodes.** ``run`` writes
  exactly one audit event per step, so no node can forget to log. That single
  property is the strongest governance argument in the project, and it is the
  thing a framework would take back into its own control.

Migrating to the real ``langgraph`` package
-------------------------------------------
This module is deliberately shaped so the migration is mechanical:

===========================  ==================================================
Here                         LangGraph
===========================  ==================================================
``Graph.add_node(name, fn)`` ``builder.add_node(name, fn)`` - the node
                             signature is already ``(state) -> dict`` patch.
``Graph.add_edge(a, b)``     ``builder.add_edge("a", "b")``
``add_edge(a, b, cond)``     ``builder.add_conditional_edges("a", router)``
                             where ``router`` returns the target name. The
                             predicates below are already pure functions of
                             state, so the router is a chain of ``if``s.
``RecoveryState``            ``TypedDict`` + ``Annotated[list, operator.add]``
                             reducers on ``trace`` / ``errors`` /
                             ``audit_event_ids`` (see ``state.py``).
``HUMAN_GATE`` terminal      ``interrupt_before=["human_approval_gate"]`` plus
                             a checkpointer, then ``.update_state()`` and
                             resume on approval.
``MAX_GRAPH_STEPS``          ``config={"recursion_limit": N}``
``on_step`` audit hook       a ``CallbackHandler`` on the compiled graph.
===========================  ==================================================

The one thing that would need real thought is the approval gate: LangGraph's
``interrupt_before`` suspends a *live* run against a checkpointer, whereas the
HTTP service here ends the run and resumes via a separate decision endpoint.
See ``nodes.human_approval_gate`` for why that is the honest model for a
stateless API.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..config import MAX_GRAPH_STEPS
from ..models import NodeTrace
from .state import RecoveryState

START = "__start__"
END = "__end__"

NodeFn = Callable[[RecoveryState, Any], dict]
Predicate = Callable[[RecoveryState], bool]


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    condition: Predicate | None = None
    label: str = ""


class GraphError(RuntimeError):
    pass


class Graph:
    def __init__(self) -> None:
        self._nodes: dict[str, NodeFn] = {}
        self._edges: list[Edge] = []

    # ----------------------------------------------------------- definition

    def add_node(self, name: str, fn: NodeFn) -> Graph:
        if name in self._nodes:
            raise GraphError(f"duplicate node: {name}")
        self._nodes[name] = fn
        return self

    def add_edge(
        self,
        source: str,
        target: str,
        condition: Predicate | None = None,
        label: str = "",
    ) -> Graph:
        self._edges.append(Edge(source, target, condition, label))
        return self

    @property
    def node_names(self) -> list[str]:
        return list(self._nodes)

    @property
    def edges(self) -> list[Edge]:
        return list(self._edges)

    def validate(self) -> None:
        """Every declared node must be reachable from START."""
        seen: set[str] = set()
        frontier = [START]
        while frontier:
            current = frontier.pop()
            for edge in self._edges:
                if edge.source == current and edge.target not in seen:
                    seen.add(edge.target)
                    frontier.append(edge.target)
        unreachable = set(self._nodes) - seen
        if unreachable:
            raise GraphError(f"unreachable nodes: {sorted(unreachable)}")

    # ------------------------------------------------------------- routing

    def _next(self, source: str, state: RecoveryState) -> str | None:
        """First edge whose condition holds wins; unconditional edges last."""
        fallback: str | None = None
        for edge in self._edges:
            if edge.source != source:
                continue
            if edge.condition is None:
                if fallback is None:
                    fallback = edge.target
                continue
            if edge.condition(state):
                return edge.target
        return fallback

    # ------------------------------------------------------------ execution

    def run(
        self,
        state: RecoveryState,
        deps: Any,
        *,
        on_step: Callable[[str, RecoveryState, NodeTrace], str | None] | None = None,
    ) -> RecoveryState:
        """Drive the graph to completion.

        ``on_step`` is the audit hook. It is called by the runtime after every
        node, which is precisely why a node cannot skip logging. It may return
        an audit event id to record on the state.
        """
        current = self._next(START, state)
        steps = 0

        while current not in (None, END):
            if steps >= MAX_GRAPH_STEPS:
                state = state.model_copy(
                    update={
                        "errors": [*state.errors, f"graph exceeded {MAX_GRAPH_STEPS} steps"],
                    }
                )
                break
            steps += 1

            node_name = str(current)
            fn = self._nodes.get(node_name)
            if fn is None:
                raise GraphError(f"edge points at undefined node: {node_name}")

            started_at = datetime.now(UTC)
            clock = time.perf_counter()
            outcome = "ok"
            summary = ""

            try:
                patch = fn(state, deps) or {}
                summary = str(patch.pop("_summary", ""))
            except Exception as exc:  # noqa: BLE001 - a node failure must not 500 the API
                outcome = "error"
                summary = f"{type(exc).__name__}: {exc}"
                patch = {"errors": [*state.errors, f"{node_name}: {summary}"]}

            latency_ms = int((time.perf_counter() - clock) * 1000)
            state = state.model_copy(update=patch)

            trace = NodeTrace(
                node=node_name,
                started_at=started_at,
                latency_ms=latency_ms,
                provider=state.provider_name,
                model=state.model_name,
                outcome=outcome,  # type: ignore[arg-type]
                summary=summary,
            )

            # Route before recording the trace so `next_node` is accurate.
            nxt = FINALIZE if outcome == "error" and node_name != FINALIZE else self._next(
                node_name, state
            )
            trace = trace.model_copy(update={"next_node": nxt})

            event_id = on_step(node_name, state, trace) if on_step else None
            update: dict[str, Any] = {"trace": [*state.trace, trace]}
            if event_id:
                update["audit_event_ids"] = [*state.audit_event_ids, event_id]
            state = state.model_copy(update=update)

            current = nxt

        return state

    # --------------------------------------------------------- visualisation

    def to_mermaid(self) -> str:
        """Generate the architecture diagram from the graph itself.

        The README embeds this output and a test asserts they match, so the
        diagram cannot drift away from the code it documents.
        """
        lines = ["flowchart TD", "    __start__([start])", "    __end__([end])"]
        for name in self._nodes:
            lines.append(f"    {name}[{name}]")
        for edge in self._edges:
            arrow = f"-- {edge.label} -->" if edge.label else "-->"
            lines.append(f"    {edge.source} {arrow} {edge.target}")
        return "\n".join(lines)

    def describe(self) -> dict[str, Any]:
        return {
            "nodes": self.node_names,
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "label": e.label,
                    "conditional": e.condition is not None,
                }
                for e in self._edges
            ],
            "mermaid": self.to_mermaid(),
        }


# Imported by ``run`` for the error route; defined in nodes.py but named here
# to keep the runtime free of a circular import.
FINALIZE = "finalize"
