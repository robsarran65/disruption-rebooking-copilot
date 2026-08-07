"""Every Pydantic shape in the system.

This module is the contract shared by the services, the agent graph, the API
routes, the tests, and the UI. Nothing else defines a data structure that
crosses a module boundary.

Conventions:
  * All datetimes are timezone-aware UTC.
  * Enums subclass ``str`` so they serialise to plain strings for the UI.
  * Models are frozen only where identity matters (audit events); the rest are
    mutable because the agent graph builds them up across nodes.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------


class CabinClass(str, Enum):
    FIRST = "FIRST"
    BUSINESS = "BUSINESS"
    PREMIUM_ECONOMY = "PREMIUM_ECONOMY"
    ECONOMY = "ECONOMY"


#: Cabin ranking, highest first. Used to compute ``cabin_delta``.
CABIN_ORDER: list[CabinClass] = [
    CabinClass.FIRST,
    CabinClass.BUSINESS,
    CabinClass.PREMIUM_ECONOMY,
    CabinClass.ECONOMY,
]


def cabin_rank(cabin: CabinClass) -> int:
    """0 = FIRST … 3 = ECONOMY. Lower is a better cabin."""
    return CABIN_ORDER.index(cabin)


class FareBrand(str, Enum):
    FLEX = "FLEX"
    SEMI_FLEX = "SEMI_FLEX"
    RESTRICTED = "RESTRICTED"
    BASIC = "BASIC"


class LoyaltyTier(str, Enum):
    NONE = "NONE"
    SILVER = "SILVER"
    GOLD = "GOLD"
    PLATINUM = "PLATINUM"
    DIAMOND = "DIAMOND"


class FlightStatus(str, Enum):
    SCHEDULED = "SCHEDULED"
    DELAYED = "DELAYED"
    CANCELLED = "CANCELLED"
    DEPARTED = "DEPARTED"
    ARRIVED = "ARRIVED"


class DisruptionType(str, Enum):
    CANCELLATION = "CANCELLATION"
    DELAY = "DELAY"
    DIVERSION = "DIVERSION"
    MISCONNECT = "MISCONNECT"
    DOWNGAUGE = "DOWNGAUGE"


class DisruptionCause(str, Enum):
    WEATHER = "WEATHER"
    ATC = "ATC"
    CARRIER_MAINTENANCE = "CARRIER_MAINTENANCE"
    CREW = "CREW"
    SECURITY = "SECURITY"
    BIRD_STRIKE = "BIRD_STRIKE"


class SpecialNeed(str, Enum):
    UMNR = "UMNR"  # unaccompanied minor
    WCHR = "WCHR"  # wheelchair, can walk short distances
    WCHC = "WCHC"  # wheelchair, immobile
    MEDICAL = "MEDICAL"
    SERVICE_ANIMAL = "SERVICE_ANIMAL"
    INFANT_IN_ARMS = "INFANT_IN_ARMS"
    DEAF = "DEAF"
    BLIND = "BLIND"


class Channel(str, Enum):
    SMS = "SMS"
    EMAIL = "EMAIL"
    PUSH = "PUSH"


class PlanStatus(str, Enum):
    DRAFT = "DRAFT"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    AUTO_ESCALATED = "AUTO_ESCALATED"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


Severity = Literal["LOW", "MEDIUM", "HIGH", "SEVERE"]
Jurisdiction = Literal["EU", "UK", "US", "CA", "OTHER"]
DistanceBand = Literal["SHORT", "MEDIUM", "LONG", "NA"]
Regime = Literal["EU261", "DOT", "NONE"]
GuardrailSeverity = Literal["INFO", "WARN", "BLOCK"]
RebookStrategy = Literal[
    "SAME_CARRIER_DIRECT",
    "SAME_CARRIER_CONNECT",
    "INTERLINE",
    "NEXT_DAY",
    "GROUND_TRANSPORT",
    "DOWNGRADE_PROTECT",
]


# --------------------------------------------------------------------------
# Reference data
# --------------------------------------------------------------------------


class Airport(BaseModel):
    code: str = Field(min_length=3, max_length=3)
    name: str
    city: str
    country: str
    tz: str
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)


class Flight(BaseModel):
    flight_id: str
    carrier: str
    operating_carrier: str
    flight_number: str
    origin: str = Field(min_length=3, max_length=3)
    destination: str = Field(min_length=3, max_length=3)
    scheduled_departure: datetime
    scheduled_arrival: datetime
    estimated_departure: datetime | None = None
    estimated_arrival: datetime | None = None
    status: FlightStatus = FlightStatus.SCHEDULED
    aircraft_type: str
    capacity: dict[CabinClass, int]
    seats_available: dict[CabinClass, int]
    is_partner: bool = False
    great_circle_km: int
    block_minutes: int
    on_time_performance: float = Field(ge=0.0, le=1.0)

    @field_validator("scheduled_departure", "scheduled_arrival", mode="after")
    @classmethod
    def _must_be_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("datetimes must be timezone-aware")
        return v

    @property
    def delay_minutes(self) -> int:
        """Minutes late vs the schedule, using estimates when present."""
        if self.estimated_arrival is None:
            return 0
        delta = (self.estimated_arrival - self.scheduled_arrival).total_seconds() / 60
        return max(0, int(delta))

    def seats_for(self, cabin: CabinClass) -> int:
        return self.seats_available.get(cabin, 0)


class Passenger(BaseModel):
    passenger_id: str
    first_name: str
    last_name: str
    email: str
    phone_e164: str
    date_of_birth: date | None = None
    loyalty_tier: LoyaltyTier = LoyaltyTier.NONE
    loyalty_number: str | None = None
    lifetime_value_usd: float = 0.0
    special_needs: list[SpecialNeed] = Field(default_factory=list)
    is_unaccompanied_minor: bool = False
    preferred_language: str = "en"
    preferred_channel: Channel = Channel.EMAIL
    consent_sms: bool = True

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"


class Segment(BaseModel):
    segment_id: str
    flight_id: str
    origin: str
    destination: str
    scheduled_departure: datetime
    scheduled_arrival: datetime
    cabin: CabinClass
    seat: str | None = None
    sequence: int = Field(ge=1)
    connection_minutes_to_next: int | None = None
    min_connect_time_minutes: int | None = None


class Booking(BaseModel):
    booking_id: str
    record_locator: str
    passenger_ids: list[str]
    party_size: int = Field(ge=1)
    segments: list[Segment]
    cabin: CabinClass
    fare_brand: FareBrand
    fare_paid_usd: float = Field(ge=0)
    checked_bags: int = 0
    ancillaries: list[str] = Field(default_factory=list)
    booking_channel: Literal["DIRECT", "OTA", "CORPORATE"] = "DIRECT"
    corporate_account: str | None = None
    jurisdiction: Jurisdiction = "US"

    @property
    def origin(self) -> str:
        return self.segments[0].origin

    @property
    def final_destination(self) -> str:
        return self.segments[-1].destination

    @property
    def original_arrival(self) -> datetime:
        return self.segments[-1].scheduled_arrival

    @property
    def original_departure(self) -> datetime:
        return self.segments[0].scheduled_departure

    @property
    def original_connections(self) -> int:
        return max(0, len(self.segments) - 1)


class Disruption(BaseModel):
    disruption_id: str
    type: DisruptionType
    cause: DisruptionCause
    is_carrier_controllable: bool
    flight_id: str
    station: str
    declared_at: datetime
    new_departure: datetime | None = None
    delay_minutes: int | None = None
    severity: Severity
    description: str


# --------------------------------------------------------------------------
# Engine outputs
# --------------------------------------------------------------------------


class Entitlements(BaseModel):
    """What the airline owes this booking, and the rule that says so."""

    regime: Regime
    distance_band: DistanceBand
    cash_compensation_usd: float = 0.0
    duty_of_care: list[str] = Field(default_factory=list)
    rebooking_right: str = "next_available_own_metal"
    refund_eligible: bool = False
    reasoning: list[str] = Field(default_factory=list)
    policy_version: str


class ImpactAssessment(BaseModel):
    booking_id: str
    passenger_ids: list[str]
    party_size: int
    original_arrival: datetime
    projected_arrival_if_no_action: datetime | None = None
    missed_connection: bool = False
    downline_segments_at_risk: list[str] = Field(default_factory=list)
    misconnect_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    priority_score: float = Field(default=0.0, ge=0.0, le=100.0)
    entitlements: Entitlements
    special_handling: list[SpecialNeed] = Field(default_factory=list)
    situation_summary: str = ""
    notes: list[str] = Field(default_factory=list)


class RebookingOption(BaseModel):
    option_id: str
    booking_id: str
    strategy: RebookStrategy
    segments: list[Segment]
    first_departure: datetime
    final_arrival: datetime
    delay_vs_original_minutes: int
    connections: int
    same_carrier: bool
    cabin: CabinClass
    cabin_delta: int = 0
    seats_confirmed: int = 0
    seats_short: int = 0
    estimated_cost_usd: float = 0.0
    cost_breakdown: dict[str, float] = Field(default_factory=dict)
    compensation_exposure_usd: float = 0.0
    #: Entitlements recomputed for *this option's* arrival delay. Distinct from
    #: the assessment's no-action entitlements: rebooking a passenger inside
    #: the EU261 threshold removes the cash liability, and an option that gets
    #: them home the same day removes the hotel. Messaging must quote these,
    #: never the no-action set, or it promises care that is not owed.
    entitlements: Entitlements | None = None
    downline_impact_count: int = 0
    feasible: bool = True
    infeasibility_reasons: list[str] = Field(default_factory=list)
    factors: dict[str, float] = Field(default_factory=dict)
    weighted_contributions: dict[str, float] = Field(default_factory=dict)
    score: float = 0.0
    rationale: list[str] = Field(default_factory=list)
    rank: int | None = None


class PassengerMessage(BaseModel):
    message_id: str
    plan_id: str
    channel: Channel
    language: str = "en"
    subject: str | None = None
    body: str
    character_count: int = 0
    tone: Literal["apologetic_direct", "reassuring", "urgent"] = "apologetic_direct"
    entitlements_stated: list[str] = Field(default_factory=list)
    facts_referenced: list[str] = Field(default_factory=list)
    generated_by: str = "offline-deterministic-v1"
    generated_at: datetime


# --------------------------------------------------------------------------
# Governance
# --------------------------------------------------------------------------


class GuardrailCheck(BaseModel):
    name: str
    passed: bool
    severity: GuardrailSeverity
    detail: str
    evidence: list[str] = Field(default_factory=list)


class GovernanceVerdict(BaseModel):
    verdict_id: str
    plan_id: str
    risk_level: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    requires_human_approval: bool = True
    auto_escalate: bool = False
    escalation_reasons: list[str] = Field(default_factory=list)
    checks: list[GuardrailCheck] = Field(default_factory=list)
    policy_version: str
    evaluated_at: datetime

    @property
    def blocking_failures(self) -> list[GuardrailCheck]:
        return [c for c in self.checks if not c.passed and c.severity == "BLOCK"]


class ApprovalDecision(BaseModel):
    decision_id: str
    plan_id: str
    decision: Literal["APPROVE", "REJECT", "REQUEST_CHANGES"]
    approver_id: str
    approver_role: str
    reason: str | None = None
    edited_message_body: str | None = None
    decided_at: datetime
    resulting_status: PlanStatus
    audit_event_id: str


class AuditEvent(BaseModel):
    """Append-only, hash-chained record of one agent or human action.

    ``hash`` covers every other field plus ``prev_hash``, so any edit to a
    stored line breaks verification from that sequence onward.
    """

    model_config = {"frozen": True}

    event_id: str
    sequence: int
    timestamp: datetime
    plan_id: str | None = None
    disruption_id: str | None = None
    booking_id: str | None = None
    node: str
    action: str
    actor: str
    provider: Literal["anthropic", "offline", "none"] = "none"
    model_used: str = ""
    request_id: str | None = None
    latency_ms: int = 0
    token_usage: dict[str, int] | None = None
    confidence: float | None = None
    inputs_redacted: dict = Field(default_factory=dict)
    outputs_redacted: dict = Field(default_factory=dict)
    inputs_digest: str = ""
    prev_hash: str = "0" * 64
    hash: str = ""


class NodeTrace(BaseModel):
    node: str
    started_at: datetime
    latency_ms: int
    provider: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    outcome: Literal["ok", "skipped", "error"] = "ok"
    summary: str = ""
    next_node: str | None = None


class RecoveryPlan(BaseModel):
    plan_id: str
    disruption_id: str
    booking_id: str
    created_at: datetime
    assessment: ImpactAssessment
    options: list[RebookingOption] = Field(default_factory=list)
    infeasible_options: list[RebookingOption] = Field(default_factory=list)
    recommended_option_id: str | None = None
    confidence: float = 0.0
    messages: list[PassengerMessage] = Field(default_factory=list)
    governance: GovernanceVerdict | None = None
    status: PlanStatus = PlanStatus.DRAFT
    provider: Literal["anthropic", "offline"] = "offline"
    model_used: str = "offline-deterministic-v1"
    degraded: bool = False
    total_latency_ms: int = 0
    trace: list[NodeTrace] = Field(default_factory=list)
    audit_event_ids: list[str] = Field(default_factory=list)
    decision: ApprovalDecision | None = None

    @property
    def recommended_option(self) -> RebookingOption | None:
        return next((o for o in self.options if o.option_id == self.recommended_option_id), None)


# --------------------------------------------------------------------------
# API request / response envelopes
# --------------------------------------------------------------------------


class PlanRequest(BaseModel):
    booking_id: str
    force_offline: bool = False
    weights: dict[str, float] | None = None


class BatchPlanRequest(BaseModel):
    limit: int = Field(default=5, ge=1, le=25)
    force_offline: bool = False


class DecisionRequest(BaseModel):
    decision: Literal["APPROVE", "REJECT", "REQUEST_CHANGES"]
    approver_id: str
    approver_role: str = "ops_agent"
    reason: str | None = None
    edited_message_body: str | None = None


class RegenerateRequest(BaseModel):
    channel: Channel
    tone: Literal["apologetic_direct", "reassuring", "urgent"] | None = None


class ChainVerification(BaseModel):
    valid: bool
    events: int
    broken_at: int | None = None
    detail: str = ""
