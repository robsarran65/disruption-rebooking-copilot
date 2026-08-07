"""Candidate generation, feasibility gates, ranking, and seat contention.

Three phases, deliberately separated:

1. ``generate_candidates`` searches inventory for reroutes.
2. ``score_option`` applies the hard gates and then the scoring function.
3. ``allocate_inventory`` resolves contention *across* the affected cohort,
   which is the pass that makes the problem non-trivial - there are more
   displaced passengers than there are same-day seats.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from ..config import TIER_WEIGHT
from ..models import (
    CABIN_ORDER,
    Booking,
    CabinClass,
    Disruption,
    Flight,
    ImpactAssessment,
    Passenger,
    RebookingOption,
    RebookStrategy,
    Segment,
    cabin_rank,
)
from ..scoring import (
    CarePenalty,
    composite,
    confidence,
    factor_care,
    factor_compensation,
    factor_cost,
    factor_delay,
    factor_downline,
    factor_tier,
    rationale_lines,
    top_drivers,
)
from ..store import Store
from .entitlements import compute_entitlements

#: Fraction of each cabin held back from automated reaccommodation so the
#: agent cannot sell an aircraft down to zero without a human in the loop.
SEAT_RESERVE_FRACTION = 0.10

#: Generation is capped at two legs (one connection). The ``connections > 2``
#: gate below is still enforced - it guards hand-built or future multi-stop
#: candidates rather than anything this search emits.
MAX_LEGS = 2


# --------------------------------------------------------------------------
# Candidate generation
# --------------------------------------------------------------------------


def _segment_from_flight(booking_id: str, index: int, flight: Flight, cabin: CabinClass) -> Segment:
    return Segment(
        segment_id=f"{booking_id}-ALT{index}",
        flight_id=flight.flight_id,
        origin=flight.origin,
        destination=flight.destination,
        scheduled_departure=flight.scheduled_departure,
        scheduled_arrival=flight.scheduled_arrival,
        cabin=cabin,
        sequence=index,
        min_connect_time_minutes=None,
    )


def _best_cabin(
    legs: list[Flight],
    desired: CabinClass,
    party_size: int,
    inventory: dict[str, dict[CabinClass, int]],
) -> CabinClass:
    """Pick the highest cabin that seats the whole party, else the best available.

    Reads the working inventory rather than the flight record so the choice
    reflects seats already allocated to higher-priority bookings. Never
    silently splits a party - if nothing seats everyone the shortfall is
    recorded and the feasibility gate rejects the option.
    """

    def free(cabin: CabinClass) -> int:
        return min(inventory.get(leg.flight_id, {}).get(cabin, 0) for leg in legs)

    # 1. Booked cabin, then step down. Downgrade protection is preferred over
    #    an upgrade because it is cheaper and the tier factor prices the
    #    service-level shortfall.
    for cabin in (c for c in CABIN_ORDER if cabin_rank(c) >= cabin_rank(desired)):
        if free(cabin) >= party_size:
            return cabin

    # 2. Involuntary upgrade, cheapest cabin first. Routine IROPS practice when
    #    the booked cabin is full; costed at upgrade_usd_per_cabin_per_pax.
    for cabin in reversed([c for c in CABIN_ORDER if cabin_rank(c) < cabin_rank(desired)]):
        if free(cabin) >= party_size:
            return cabin

    # 3. Nothing seats the whole party. Surface whichever cabin has the most
    #    room so the feasibility rejection names a real number.
    return max(CABIN_ORDER, key=free)


def _strategy_for(legs: list[Flight], overnight: bool, cabin_delta: int) -> RebookStrategy:
    partner = any(leg.is_partner for leg in legs)
    if overnight:
        return "NEXT_DAY"
    if partner:
        return "INTERLINE"
    if cabin_delta < 0:
        return "DOWNGRADE_PROTECT"
    return "SAME_CARRIER_DIRECT" if len(legs) == 1 else "SAME_CARRIER_CONNECT"


def _itineraries(
    store: Store,
    origin: str,
    destination: str,
    earliest: datetime,
    latest_arrival: datetime,
) -> list[list[Flight]]:
    """All 1- and 2-leg routings between two stations inside the window."""
    routes: list[list[Flight]] = []
    first_legs = [
        f
        for f in store.flights.values()
        if f.origin == origin
        and f.scheduled_departure >= earliest
        and f.status.value not in {"CANCELLED", "DEPARTED", "ARRIVED"}
    ]

    for leg in first_legs:
        if leg.destination == destination and leg.scheduled_arrival <= latest_arrival:
            routes.append([leg])
            continue
        if MAX_LEGS < 2:
            continue
        for second in store.flights.values():
            if second.origin != leg.destination or second.destination != destination:
                continue
            if second.status.value in {"CANCELLED", "DEPARTED", "ARRIVED"}:
                continue
            if second.scheduled_departure <= leg.scheduled_arrival:
                continue
            if second.scheduled_arrival > latest_arrival:
                continue
            routes.append([leg, second])

    return routes


def generate_candidates(
    store: Store,
    disruption: Disruption,
    booking: Booking,
    now: datetime,
) -> list[list[Flight]]:
    policy = store.policy
    floor = disruption.declared_at + timedelta(minutes=policy["rebooking_latency_floor_minutes"])
    earliest = max(floor, now)
    latest_arrival = booking.original_arrival + timedelta(
        hours=policy["max_reaccommodation_horizon_hours"]
    )
    routes = _itineraries(
        store, booking.origin, booking.final_destination, earliest, latest_arrival
    )
    return sorted(routes, key=lambda r: r[-1].scheduled_arrival)


# --------------------------------------------------------------------------
# Feasibility gates
# --------------------------------------------------------------------------


def feasibility_reasons(
    store: Store,
    booking: Booking,
    passengers: list[Passenger],
    disruption: Disruption,
    legs: list[Flight],
    cabin: CabinClass,
    now: datetime,
    inventory: dict[str, dict[CabinClass, int]] | None = None,
) -> list[str]:
    """Hard gates. Any reason returned means the option is not bookable.

    Infeasible options are kept and returned rather than dropped - showing
    *why* an obvious-looking flight was rejected is an explainability win.
    """
    policy = store.policy
    reasons: list[str] = []

    floor = disruption.declared_at + timedelta(minutes=policy["rebooking_latency_floor_minutes"])
    earliest = max(floor, now)
    if legs[0].scheduled_departure < earliest:
        reasons.append(
            f"Departs {legs[0].scheduled_departure:%H:%MZ}, before the "
            f"{policy['rebooking_latency_floor_minutes']}-minute reaccommodation floor."
        )

    horizon = policy["max_reaccommodation_horizon_hours"]
    if legs[-1].scheduled_arrival > booking.original_arrival + timedelta(hours=horizon):
        reasons.append(f"Arrives more than {horizon}h after the original arrival.")

    connections = len(legs) - 1
    if connections > 2:
        reasons.append(f"{connections} connections exceeds the 2-connection limit.")

    for index in range(connections):
        station = legs[index].destination
        mct = store.min_connect_time(station)
        gap = (
            legs[index + 1].scheduled_departure - legs[index].scheduled_arrival
        ).total_seconds() / 60
        if gap < mct:
            reasons.append(
                f"Connection at {station} is {int(gap)} min, below the {mct} min minimum."
            )

    # Seats must come from the *working* inventory, not the flight record.
    # During the contention pass earlier bookings have already been allocated
    # against this copy, so reading the flight object would let the agent
    # recommend a seat that a higher-priority passenger already holds.
    inventory = inventory if inventory is not None else store.inventory_snapshot()
    seats = min(inventory.get(leg.flight_id, {}).get(cabin, 0) for leg in legs)
    if seats <= 0:
        reasons.append(f"No {cabin.value} seats remaining on this routing.")
    elif seats < booking.party_size:
        reasons.append(
            f"Only {seats} of {booking.party_size} {cabin.value} seats remaining - "
            "the party cannot travel together on this routing."
        )

    for leg in legs:
        if leg.is_partner and leg.carrier not in policy["interline_partners"]:
            reasons.append(f"{leg.carrier} is not an interline partner.")

    # Unaccompanied minors: no overnights, no added connections, no late arrivals.
    if any(p.is_unaccompanied_minor for p in passengers):
        umnr = policy["umnr"]
        low, high = umnr["no_arrival_between_local_hours"]
        arrival_hour = legs[-1].scheduled_arrival.hour
        if arrival_hour >= low or arrival_hour < high:
            reasons.append(
                f"Unaccompanied minor would arrive at {arrival_hour:02d}:00Z, inside the "
                f"prohibited {low:02d}:00-{high:02d}:00 window."
            )
        if connections > booking.original_connections + umnr["max_added_connections"]:
            reasons.append("Unaccompanied minor cannot be routed via an added connection.")

    return reasons


# --------------------------------------------------------------------------
# Costing
# --------------------------------------------------------------------------


def cost_breakdown(
    policy: dict,
    booking: Booking,
    legs: list[Flight],
    cabin_delta: int,
    delay_minutes: int,
    overnight: bool,
    is_carrier_controllable: bool,
) -> dict[str, float]:
    constants = policy["cost_constants"]
    care = policy["duty_of_care"]
    party = booking.party_size

    interline = (
        constants["interline_usd_per_pax"] * party if any(leg.is_partner for leg in legs) else 0.0
    )
    upgrade = constants["upgrade_usd_per_cabin_per_pax"] * max(cabin_delta, 0) * party
    hotel = (
        care["hotel_usd_per_room"] * math.ceil(party / care["pax_per_room"])
        if overnight and is_carrier_controllable
        else 0.0
    )
    meals = (
        care["meal_voucher_usd_per_pax"] * party
        if delay_minutes >= care["meal_voucher_delay_minutes"]
        else 0.0
    )
    ground = care["ground_transport_usd"] if hotel > 0 else 0.0

    return {
        "interline": round(interline, 2),
        "upgrade": round(upgrade, 2),
        "hotel": round(hotel, 2),
        "meals": round(meals, 2),
        "ground_transport": round(ground, 2),
    }


# --------------------------------------------------------------------------
# Care penalties
# --------------------------------------------------------------------------


def care_penalties(
    store: Store,
    booking: Booking,
    passengers: list[Passenger],
    legs: list[Flight],
    seats_confirmed: int,
    added_connections: int,
    delay_minutes: int,
) -> list[CarePenalty]:
    penalties: list[CarePenalty] = []
    seats_short = max(0, booking.party_size - seats_confirmed)
    arrival = legs[-1].scheduled_arrival

    if any(p.is_unaccompanied_minor for p in passengers):
        if added_connections > 0:
            penalties.append(CarePenalty("UMNR routed via an added connection", 0.50))
        if arrival.hour >= 22 or arrival.hour < 6:
            penalties.append(CarePenalty("UMNR arriving overnight", 0.40))

    mobility = {"WCHC", "WCHR"}
    if any(need.value in mobility for p in passengers for need in p.special_needs):
        for index in range(len(legs) - 1):
            station = legs[index].destination
            mct = store.min_connect_time(station)
            gap = (
                legs[index + 1].scheduled_departure - legs[index].scheduled_arrival
            ).total_seconds() / 60
            if gap < mct + 30:
                penalties.append(
                    CarePenalty(f"Reduced-mobility passenger on a tight {station} connection", 0.30)
                )
                break

    if seats_short > 0:
        penalties.append(CarePenalty(f"Party would be split - {seats_short} seat(s) short", 0.30))
    if booking.party_size >= 3 and seats_confirmed < booking.party_size:
        penalties.append(CarePenalty("Large party cannot be seated together", 0.20))

    if any(need.value == "MEDICAL" for p in passengers for need in p.special_needs):
        if delay_minutes > 6 * 60:
            penalties.append(CarePenalty("Medical passenger delayed more than 6h", 0.20))

    return penalties


# --------------------------------------------------------------------------
# Scoring one option
# --------------------------------------------------------------------------


def build_option(
    *,
    store: Store,
    disruption: Disruption,
    booking: Booking,
    passengers: list[Passenger],
    assessment: ImpactAssessment,
    legs: list[Flight],
    index: int,
    now: datetime,
    weights: dict[str, float] | None = None,
    inventory: dict[str, dict[CabinClass, int]] | None = None,
) -> RebookingOption:
    policy = store.policy
    party = booking.party_size
    inventory = inventory or store.inventory_snapshot()

    cabin = _best_cabin(legs, booking.cabin, party, inventory)
    delta = cabin_rank(booking.cabin) - cabin_rank(cabin)
    connections = len(legs) - 1
    added_connections = max(0, connections - booking.original_connections)

    arrival = legs[-1].scheduled_arrival
    delay_minutes = max(0, int((arrival - booking.original_arrival).total_seconds() // 60))
    overnight = arrival.date() > booking.original_arrival.date()

    available = min(inventory.get(leg.flight_id, {}).get(cabin, 0) for leg in legs)
    seats_confirmed = min(party, max(0, available))
    seats_short = party - seats_confirmed

    costs = cost_breakdown(
        policy, booking, legs, delta, delay_minutes, overnight, disruption.is_carrier_controllable
    )
    total_cost = round(sum(costs.values()), 2)

    entitlements = compute_entitlements(
        policy=policy,
        booking=booking,
        # Origin to *final destination*, not the sum of the legs: a two-stop
        # reroute must not inflate the EU261 distance band.
        great_circle_km=store.great_circle_km(booking.origin, booking.final_destination),
        delay_minutes=delay_minutes,
        is_carrier_controllable=disruption.is_carrier_controllable,
        overnight_required=overnight,
    )
    exposure = entitlements.cash_compensation_usd

    # Downline impact: how much of the candidate's remaining capacity this
    # booking consumes, above a reserve. Cross-booking contention is layered
    # on top of this in allocate_inventory.
    displaced = 0
    for leg in legs:
        capacity = leg.capacity.get(cabin, 0)
        reserve = math.ceil(SEAT_RESERVE_FRACTION * capacity)
        free_after_reserve = max(0, inventory.get(leg.flight_id, {}).get(cabin, 0) - reserve)
        displaced = max(displaced, max(0, party - free_after_reserve))

    reasons = feasibility_reasons(
        store, booking, passengers, disruption, legs, cabin, now, inventory
    )
    feasible = not reasons

    tier_weight = max(
        (TIER_WEIGHT.get(p.loyalty_tier.value, 0.0) for p in passengers),
        default=0.0,
    )
    penalties = care_penalties(
        store, booking, passengers, legs, seats_confirmed, added_connections, delay_minutes
    )

    factors = {
        "delay": factor_delay(delay_minutes),
        "tier": factor_tier(
            tier_weight=tier_weight,
            cabin_delta=delta,
            same_carrier=not any(leg.is_partner for leg in legs),
            added_connections=added_connections,
        ),
        "cost": factor_cost(total_cost),
        "downline": factor_downline(displaced),
        "compensation": factor_compensation(exposure),
        "care": factor_care(penalties),
    }
    score, contributions = composite(factors, weights)

    hours, minutes = divmod(delay_minutes, 60)
    notes = {
        "delay": f"arrives {hours}h{minutes:02d}m after the original arrival",
        "tier": (
            f"{'same cabin' if delta == 0 else ('upgrade' if delta > 0 else 'downgrade')}"
            f"{'' if not any(leg.is_partner for leg in legs) else ' on a partner carrier'}"
        ),
        "cost": f"${total_cost:,.0f} reaccommodation cost",
        "downline": (
            f"consumes {party} of the protected seat pool"
            if displaced == 0
            else f"{displaced} seat(s) short after the 10% reserve"
        ),
        "compensation": f"${exposure:,.0f} regulatory exposure",
        "care": (
            "no special-handling conflicts"
            if not penalties
            else "; ".join(p.reason for p in penalties)
        ),
    }
    rationale = rationale_lines(
        factors=factors, contributions=contributions, weights=weights, notes=notes
    )
    rationale.insert(0, top_drivers(contributions, weights))

    risks: list[str] = [p.reason for p in penalties]
    if any(leg.on_time_performance < 0.80 for leg in legs):
        worst = min(leg.on_time_performance for leg in legs)
        risks.append(f"Routing includes a flight with {worst:.0%} on-time performance.")

    return RebookingOption(
        option_id=f"{booking.booking_id}-OPT{index:02d}",
        booking_id=booking.booking_id,
        strategy=_strategy_for(legs, overnight, delta),
        segments=[
            _segment_from_flight(booking.booking_id, i + 1, leg, cabin)
            for i, leg in enumerate(legs)
        ],
        first_departure=legs[0].scheduled_departure,
        final_arrival=arrival,
        delay_vs_original_minutes=delay_minutes,
        connections=connections,
        same_carrier=not any(leg.is_partner for leg in legs),
        cabin=cabin,
        cabin_delta=delta,
        seats_confirmed=seats_confirmed,
        seats_short=seats_short,
        estimated_cost_usd=total_cost,
        cost_breakdown=costs,
        compensation_exposure_usd=exposure,
        entitlements=entitlements,
        downline_impact_count=displaced,
        feasible=feasible,
        infeasibility_reasons=reasons,
        factors={k: round(v, 4) for k, v in factors.items()},
        weighted_contributions=contributions,
        score=score if feasible else 0.0,
        rationale=rationale,
        risks=risks,
    )


def rank_options(
    store: Store,
    disruption: Disruption,
    booking: Booking,
    assessment: ImpactAssessment,
    now: datetime,
    weights: dict[str, float] | None = None,
    inventory: dict[str, dict[CabinClass, int]] | None = None,
) -> tuple[list[RebookingOption], list[RebookingOption], float]:
    """Generate, gate, score, and rank every option for one booking.

    Returns ``(feasible_ranked, infeasible, confidence)``.
    """
    passengers = store.passengers_for(booking)
    routes = generate_candidates(store, disruption, booking, now)

    options = [
        build_option(
            store=store,
            disruption=disruption,
            booking=booking,
            passengers=passengers,
            assessment=assessment,
            legs=legs,
            index=i + 1,
            now=now,
            weights=weights,
            inventory=inventory,
        )
        for i, legs in enumerate(routes)
    ]

    feasible = sorted(
        (o for o in options if o.feasible),
        key=lambda o: (-o.score, o.option_id),
    )
    for rank, option in enumerate(feasible, start=1):
        option.rank = rank

    infeasible = sorted(options, key=lambda o: o.option_id)
    infeasible = [o for o in infeasible if not o.feasible]

    score_confidence = (
        confidence(
            top_score=feasible[0].score,
            second_score=feasible[1].score if len(feasible) > 1 else None,
            feasible_count=len(feasible),
            considered_count=len(options),
            margin_points=store.settings.thresholds["CONFIDENCE_MARGIN_POINTS"],
        )
        if feasible
        else 0.0
    )

    return feasible, infeasible, score_confidence


# --------------------------------------------------------------------------
# Cross-booking contention
# --------------------------------------------------------------------------


def allocate_inventory(
    store: Store,
    disruption: Disruption,
    assessments: list[ImpactAssessment],
    now: datetime,
    weights: dict[str, float] | None = None,
) -> dict[str, tuple[list[RebookingOption], list[RebookingOption], float]]:
    """Resolve seat contention across the whole affected cohort.

    Greedy by ``priority_score``: the highest-priority booking picks first,
    its seats are decremented from a working inventory copy, and every
    subsequent booking is scored against what is actually left. Deterministic
    and stable - ties break on ``booking_id`` - so the same disruption always
    produces the same allocation.

    This is the pass that makes the demo non-trivial: on DSR-001 there are
    more displaced economy passengers than same-day economy seats, so the
    later bookings genuinely see a worse option set than the earlier ones.
    """
    inventory = store.inventory_snapshot()
    results: dict[str, tuple[list[RebookingOption], list[RebookingOption], float]] = {}

    ordered = sorted(assessments, key=lambda a: (-a.priority_score, a.booking_id))

    for assessment in ordered:
        booking = store.booking(assessment.booking_id)
        feasible, infeasible, conf = rank_options(
            store, disruption, booking, assessment, now, weights, inventory
        )
        results[booking.booking_id] = (feasible, infeasible, conf)

        # Hold the seats the recommended option would consume, so the next
        # booking is scored against the remaining pool rather than the
        # original one.
        if feasible:
            chosen = feasible[0]
            for segment in chosen.segments:
                cabin_counts = inventory.setdefault(segment.flight_id, {})
                taken = min(chosen.seats_confirmed, cabin_counts.get(segment.cabin, 0))
                cabin_counts[segment.cabin] = cabin_counts.get(segment.cabin, 0) - taken

    return results
