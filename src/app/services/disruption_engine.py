"""Impact assessment: who is affected, how badly, and in what order.

Deterministic by design. The LLM later writes a narrative *on top of* this
output, but never produces a number that reaches a decision. That separation
is the point: the decisions are auditable arithmetic, only the language is
generative.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ..config import (
    FARE_BRAND_VALUE,
    PRIORITY_WEIGHTS,
    SPECIAL_NEED_URGENCY,
    TIER_WEIGHT,
)
from ..models import (
    Booking,
    Disruption,
    DisruptionType,
    Flight,
    ImpactAssessment,
    Passenger,
    Severity,
    SpecialNeed,
)
from ..store import Store
from .entitlements import compute_entitlements

#: A cancellation has no meaningful "projected arrival" - we treat the
#: passenger as stranded until reaccommodated, and use this horizon when
#: sizing the no-action delay for entitlement purposes.
CANCELLATION_ASSUMED_DELAY_MIN = 24 * 60


def projected_delay_minutes(disruption: Disruption, flight: Flight) -> int:
    """Arrival delay if nothing is done about this disruption."""
    if disruption.type == DisruptionType.CANCELLATION:
        return CANCELLATION_ASSUMED_DELAY_MIN
    if disruption.delay_minutes is not None:
        return int(disruption.delay_minutes)
    return flight.delay_minutes


def detect_misconnect(
    store: Store,
    booking: Booking,
    disrupted_flight_id: str,
    delay_minutes: int,
) -> tuple[bool, list[str], float]:
    """Does the delay break a downline connection on this itinerary?

    Returns ``(missed, at_risk_segment_ids, risk_0_to_1)``. Risk is a soft
    signal for the UI; ``missed`` is the hard boolean the planner acts on.
    """
    at_risk: list[str] = []
    worst_risk = 0.0
    missed = False

    for index, segment in enumerate(booking.segments):
        if segment.flight_id != disrupted_flight_id:
            continue
        if index + 1 >= len(booking.segments):
            continue  # last segment, nothing downline to miss

        next_segment = booking.segments[index + 1]
        mct = segment.min_connect_time_minutes or store.min_connect_time(segment.destination)
        scheduled_connection = (
            next_segment.scheduled_departure - segment.scheduled_arrival
        ).total_seconds() / 60
        remaining = scheduled_connection - delay_minutes

        at_risk.append(next_segment.segment_id)
        if remaining < mct:
            missed = True
            worst_risk = 1.0
        else:
            # Linear ramp: comfortable at 2x MCT, certain miss at MCT.
            slack = (remaining - mct) / max(mct, 1)
            worst_risk = max(worst_risk, round(max(0.0, 1.0 - min(slack, 1.0)), 3))

    return missed, at_risk, worst_risk


def severity_for(delay_minutes: int, party_size: int, has_special_needs: bool) -> Severity:
    if delay_minutes >= 12 * 60 or (has_special_needs and delay_minutes >= 6 * 60):
        return "SEVERE"
    if delay_minutes >= 6 * 60 or party_size >= 4:
        return "HIGH"
    if delay_minutes >= 3 * 60:
        return "MEDIUM"
    return "LOW"


def priority_score(
    *,
    booking: Booking,
    passengers: list[Passenger],
    hours_disrupted: float,
    missed_connection: bool,
) -> float:
    """Order *passengers* competing for scarce seats. 0-100, higher first.

    Distinct from ``option_score``, which orders options within one booking.
    Loyalty tier is constant across a booking's options so it cannot
    discriminate between them - it belongs here instead.
    """
    tier = max(
        (TIER_WEIGHT.get(p.loyalty_tier.value, 0.0) for p in passengers),
        default=0.0,
    )
    fare = FARE_BRAND_VALUE.get(booking.fare_brand.value, 0.35)

    urgency = 0.0
    for passenger in passengers:
        if passenger.is_unaccompanied_minor:
            urgency = max(urgency, SPECIAL_NEED_URGENCY["UMNR"])
        for need in passenger.special_needs:
            urgency = max(urgency, SPECIAL_NEED_URGENCY.get(need.value, 0.3))

    onward = 1.0 if missed_connection else (0.4 if len(booking.segments) > 1 else 0.0)
    duration = min(max(hours_disrupted, 0.0), 12.0) / 12.0

    w = PRIORITY_WEIGHTS
    raw = (
        w["special_needs_urgency"] * urgency
        + w["loyalty_tier"] * tier
        + w["fare_brand"] * fare
        + w["onward_connection"] * onward
        + w["time_disrupted"] * duration
    )
    return round(raw * 100, 1)


def special_handling_for(passengers: list[Passenger]) -> list[SpecialNeed]:
    needs: list[SpecialNeed] = []
    for passenger in passengers:
        for need in passenger.special_needs:
            if need not in needs:
                needs.append(need)
    return needs


def assess_booking(
    store: Store,
    disruption: Disruption,
    booking: Booking,
    now: datetime,
) -> ImpactAssessment:
    """Full deterministic impact assessment for one booking."""
    flight = store.flight(disruption.flight_id)
    delay = projected_delay_minutes(disruption, flight)
    passengers = store.passengers_for(booking)

    missed, at_risk, risk = detect_misconnect(store, booking, disruption.flight_id, delay)

    if disruption.type == DisruptionType.CANCELLATION:
        projected_arrival = None
    else:
        projected_arrival = booking.original_arrival + timedelta(minutes=delay)

    # Overnight is judged against the passenger's origin-local calendar day.
    # UTC is a documented simplification; a production system would use the
    # station timezone from airports.json.
    overnight = delay >= CANCELLATION_ASSUMED_DELAY_MIN // 2 or (
        projected_arrival is not None
        and projected_arrival.date() > booking.original_arrival.date()
    )

    entitlements = compute_entitlements(
        policy=store.policy,
        booking=booking,
        great_circle_km=store.great_circle_km(booking.origin, booking.final_destination),
        delay_minutes=delay,
        is_carrier_controllable=disruption.is_carrier_controllable,
        overnight_required=overnight,
    )

    hours_disrupted = max(0.0, (now - disruption.declared_at).total_seconds() / 3600)
    handling = special_handling_for(passengers)

    notes: list[str] = []
    if missed:
        notes.append(
            f"Downline connection breaks: {len(at_risk)} segment(s) at risk "
            f"({', '.join(at_risk)})."
        )
    if any(p.is_unaccompanied_minor for p in passengers):
        notes.append(
            "Unaccompanied minor on this PNR - overnight and added-connection "
            "reaccommodation is prohibited by policy."
        )
    if booking.party_size >= 4:
        notes.append(
            f"Party of {booking.party_size} must be seated together; "
            "options with insufficient seats are penalised, not silently split."
        )
    if not disruption.is_carrier_controllable:
        notes.append(
            "Extraordinary circumstances: duty of care applies but cash "
            "compensation does not."
        )

    return ImpactAssessment(
        booking_id=booking.booking_id,
        passenger_ids=list(booking.passenger_ids),
        party_size=booking.party_size,
        original_arrival=booking.original_arrival,
        projected_arrival_if_no_action=projected_arrival,
        missed_connection=missed,
        downline_segments_at_risk=at_risk,
        misconnect_risk=risk,
        priority_score=priority_score(
            booking=booking,
            passengers=passengers,
            hours_disrupted=hours_disrupted,
            missed_connection=missed,
        ),
        entitlements=entitlements,
        special_handling=handling,
        situation_summary="",  # filled by the assess_disruption node
        notes=notes,
    )


def assess_disruption(
    store: Store, disruption: Disruption, now: datetime
) -> list[ImpactAssessment]:
    """Assess every booking on the disrupted flight, highest priority first."""
    assessments = [
        assess_booking(store, disruption, booking, now)
        for booking in store.bookings_for_disruption(disruption)
    ]
    return sorted(
        assessments,
        key=lambda a: (-a.priority_score, a.booking_id),
    )


def disruption_totals(assessments: list[ImpactAssessment]) -> dict[str, float | int]:
    return {
        "bookings_affected": len(assessments),
        "passengers_affected": sum(a.party_size for a in assessments),
        "misconnects": sum(1 for a in assessments if a.missed_connection),
        "special_handling_pax": sum(1 for a in assessments if a.special_handling),
        "compensation_exposure_usd": round(
            sum(a.entitlements.cash_compensation_usd for a in assessments), 2
        ),
    }
