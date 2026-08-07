"""The graph's state object.

Nodes never mutate this in place. Each returns a *patch dict*, the runtime
applies it with ``model_copy(update=...)``, and the resulting sequence of
patches is a replayable history of the run.

LangGraph migration note
------------------------
``RecoveryState`` maps to a ``TypedDict`` with ``Annotated`` reducers::

    class RecoveryState(TypedDict):
        run_id: str
        trace: Annotated[list[NodeTrace], operator.add]
        errors: Annotated[list[str], operator.add]
        ...

The list-valued fields below (``trace``, ``errors``, ``audit_event_ids``) are
the ones that would take ``operator.add`` reducers; everything else is
last-write-wins, which is LangGraph's default.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..models import (
    Booking,
    Disruption,
    Entitlements,
    Flight,
    GovernanceVerdict,
    ImpactAssessment,
    NodeTrace,
    Passenger,
    PassengerMessage,
    PlanStatus,
    RebookingOption,
)


class RecoveryState(BaseModel):
    """Everything one recovery run knows."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_id: str
    now: datetime

    disruption_id: str
    booking_id: str

    disruption: Disruption | None = None
    booking: Booking | None = None
    passengers: list[Passenger] = Field(default_factory=list)
    flights_index: dict[str, Flight] = Field(default_factory=dict)

    assessment: ImpactAssessment | None = None
    candidate_options: list[RebookingOption] = Field(default_factory=list)
    ranked_options: list[RebookingOption] = Field(default_factory=list)
    infeasible_options: list[RebookingOption] = Field(default_factory=list)
    recommended_option_id: str | None = None
    effective_entitlements: Entitlements | None = None
    confidence: float = 0.0

    fact_pack: dict[str, Any] = Field(default_factory=dict)
    messages: list[PassengerMessage] = Field(default_factory=list)
    governance: GovernanceVerdict | None = None

    status: PlanStatus = PlanStatus.DRAFT
    provider_name: str = "offline"
    model_name: str = "offline-deterministic-v1"
    degraded: bool = False
    repair_attempts: int = 0

    errors: list[str] = Field(default_factory=list)
    trace: list[NodeTrace] = Field(default_factory=list)
    audit_event_ids: list[str] = Field(default_factory=list)

    @property
    def recommended_option(self) -> RebookingOption | None:
        return next(
            (o for o in self.ranked_options if o.option_id == self.recommended_option_id),
            None,
        )
