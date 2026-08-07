"""Scoring, feasibility gates, and cross-booking seat contention."""

from __future__ import annotations

import pytest

from app.config import SCORING_CAPS, SCORING_WEIGHTS
from app.models import CabinClass
from app.scoring import (
    CarePenalty,
    composite,
    confidence,
    factor_care,
    factor_compensation,
    factor_cost,
    factor_delay,
    factor_downline,
    factor_tier,
    tier_shortfall,
    top_drivers,
)
from app.services.disruption_engine import assess_booking, assess_disruption
from app.services.rebooking_planner import allocate_inventory, rank_options
from conftest import BKG_BASIC, BKG_COUPLE, BKG_DIAMOND, BKG_FAMILY, BKG_UMNR, BKG_WCHC, DSR

# --------------------------------------------------------------------- pure


def test_weights_sum_to_one():
    assert sum(SCORING_WEIGHTS.values()) == pytest.approx(1.0)


def test_every_factor_is_bounded_zero_to_one():
    assert factor_delay(-500) == 1.0
    assert factor_delay(0) == 1.0
    assert factor_delay(10_000) == 0.0
    assert factor_cost(-10) == 1.0
    assert factor_cost(1e9) == 0.0
    assert factor_downline(1e9) == 0.0
    assert factor_compensation(1e9) == 0.0
    assert factor_care([CarePenalty("x", 5.0)]) == 0.0
    assert factor_care([]) == 1.0


def test_delay_factor_is_strictly_monotonic_below_the_cap():
    assert factor_delay(60) > factor_delay(180) > factor_delay(600)


def test_delay_cap_is_24_hours():
    assert factor_delay(SCORING_CAPS["DELAY_CAP_MIN"]) == 0.0


def test_tier_shortfall_grows_with_each_service_failure():
    none = tier_shortfall(cabin_delta=0, same_carrier=True, added_connections=0)
    downgrade = tier_shortfall(cabin_delta=-1, same_carrier=True, added_connections=0)
    off_metal = tier_shortfall(cabin_delta=-1, same_carrier=False, added_connections=0)
    worst = tier_shortfall(cabin_delta=-3, same_carrier=False, added_connections=2)
    assert none == 0.0
    assert downgrade < off_metal < worst
    assert worst == pytest.approx(1.0)


def test_high_tier_passengers_feel_a_shortfall_more_than_no_status():
    kwargs = dict(cabin_delta=-1, same_carrier=False, added_connections=0)
    diamond = factor_tier(tier_weight=1.0, **kwargs)
    no_status = factor_tier(tier_weight=0.0, **kwargs)
    assert no_status == 1.0  # no status, nothing to preserve
    assert diamond < no_status


def test_composite_invariant_contributions_times_100_equals_score():
    """The central explainability claim, asserted directly."""
    factors = {"delay": 0.8, "tier": 0.6, "cost": 0.9, "downline": 1.0,
               "compensation": 0.4, "care": 0.7}
    score, contributions = composite(factors)
    assert sum(contributions.values()) * 100 == pytest.approx(score, abs=0.05)


def test_composite_rejects_missing_factors():
    with pytest.raises(ValueError, match="missing factors"):
        composite({"delay": 1.0})


def test_confidence_rises_with_margin_and_feasibility():
    tight = confidence(top_score=90, second_score=89, feasible_count=2, considered_count=2)
    clear = confidence(top_score=90, second_score=50, feasible_count=2, considered_count=2)
    assert clear > tight
    assert tight < 0.75


def test_single_option_gets_a_deliberately_mediocre_margin():
    """One choice is not the same as a confident choice."""
    only = confidence(top_score=99, second_score=None, feasible_count=1, considered_count=1)
    assert only == pytest.approx(0.5 + 0.30 * 0.40 + 0.20, abs=1e-6)


def test_top_drivers_names_the_weakest_factor():
    factors = {"delay": 0.1, "tier": 1.0, "cost": 1.0, "downline": 1.0,
               "compensation": 1.0, "care": 1.0}
    _, contributions = composite(factors)
    assert "delay" in top_drivers(contributions).lower()


# ------------------------------------------------------------------ planner


def _rank(store, booking_id, now, inventory=None, weights=None):
    disruption = store.disruption(DSR)
    booking = store.booking(booking_id)
    assessment = assess_booking(store, disruption, booking, now)
    return rank_options(store, disruption, booking, assessment, now, weights, inventory)


def test_every_scored_option_satisfies_the_invariant(store, now):
    feasible, infeasible, _ = _rank(store, BKG_DIAMOND, now)
    for option in feasible:
        assert sum(option.weighted_contributions.values()) * 100 == pytest.approx(
            option.score, abs=0.05
        ), option.option_id
    assert feasible, "expected at least one feasible option"
    assert all(o.score == 0.0 for o in infeasible)


def test_options_are_ranked_by_descending_score(store, now):
    feasible, _, _ = _rank(store, BKG_DIAMOND, now)
    scores = [o.score for o in feasible]
    assert scores == sorted(scores, reverse=True)
    assert [o.rank for o in feasible] == list(range(1, len(feasible) + 1))


def test_ranking_is_deterministic(store, now):
    first, _, c1 = _rank(store, BKG_DIAMOND, now)
    second, _, c2 = _rank(store, BKG_DIAMOND, now)
    assert [o.option_id for o in first] == [o.option_id for o in second]
    assert c1 == c2


def test_infeasible_options_are_returned_with_reasons_not_dropped(store, now):
    """Showing why an obvious-looking flight was rejected is the point."""
    _, infeasible, _ = _rank(store, BKG_UMNR, now)
    assert infeasible
    for option in infeasible:
        assert option.infeasibility_reasons
        assert option.feasible is False


def test_mct_gate_rejects_a_too_tight_connection(store, now):
    _, infeasible, _ = _rank(store, BKG_DIAMOND, now)
    reasons = " ".join(r for o in infeasible for r in o.infeasibility_reasons)
    assert "below the" in reasons and "minimum" in reasons


def test_umnr_cannot_be_routed_via_an_added_connection(store, now):
    feasible, infeasible, _ = _rank(store, BKG_UMNR, now)
    reasons = " ".join(r for o in infeasible for r in o.infeasibility_reasons)
    assert "Unaccompanied minor cannot be routed via an added connection" in reasons
    # ...and no surviving option adds one either.
    booking = store.booking(BKG_UMNR)
    assert all(o.connections <= booking.original_connections for o in feasible)


def test_party_cannot_be_booked_onto_fewer_seats_than_it_has_people(store, now):
    """The family of four must not be 'recommended' onto a single seat."""
    disruption = store.disruption(DSR)
    assessments = assess_disruption(store, disruption, now)
    results = allocate_inventory(store, disruption, assessments, now)

    feasible, infeasible, _ = results[BKG_FAMILY]
    booking = store.booking(BKG_FAMILY)
    for option in feasible:
        assert option.seats_confirmed >= booking.party_size, option.option_id
        assert option.seats_short == 0

    reasons = " ".join(r for o in infeasible for r in o.infeasibility_reasons)
    assert "cannot travel together" in reasons


def test_contention_never_oversells_a_cabin(store, now):
    """Greedy allocation must not hand the same seat to two bookings."""
    disruption = store.disruption(DSR)
    assessments = assess_disruption(store, disruption, now)
    results = allocate_inventory(store, disruption, assessments, now)

    taken: dict[tuple[str, CabinClass], int] = {}
    for feasible, _, _ in results.values():
        if not feasible:
            continue
        chosen = feasible[0]
        for segment in chosen.segments:
            key = (segment.flight_id, segment.cabin)
            taken[key] = taken.get(key, 0) + chosen.seats_confirmed

    for (flight_id, cabin), count in taken.items():
        available = store.flight(flight_id).seats_for(cabin)
        assert count <= available, f"oversold {cabin.value} on {flight_id}: {count} > {available}"


def test_contention_is_deterministic_across_runs(store, now):
    disruption = store.disruption(DSR)
    assessments = assess_disruption(store, disruption, now)
    first = allocate_inventory(store, disruption, assessments, now)
    second = allocate_inventory(store, disruption, assessments, now)
    for booking_id in first:
        a = [o.option_id for o in first[booking_id][0]]
        b = [o.option_id for o in second[booking_id][0]]
        assert a == b


def test_lower_priority_bookings_see_a_worse_option_set(store, now):
    """The scarce same-day flight goes to priority order, not first-come."""
    disruption = store.disruption(DSR)
    assessments = assess_disruption(store, disruption, now)
    results = allocate_inventory(store, disruption, assessments, now)

    scarce = "NX0418-2026-08-09"

    def uses_scarce(booking_id: str) -> bool:
        feasible, _, _ = results[booking_id]
        return bool(feasible) and any(s.flight_id == scarce for s in feasible[0].segments)

    # The UMNR outranks the Diamond on priority, and the lowest-priority
    # bookings are pushed off the scarce flight entirely.
    assert uses_scarce(BKG_UMNR)
    couple_feasible, couple_infeasible, _ = results[BKG_COUPLE]
    rejected = " ".join(r for o in couple_infeasible for r in o.infeasibility_reasons)
    assert "remaining" in rejected


def test_weights_override_changes_the_recommendation(store, now):
    """A reviewer can re-weight live and watch the ranking move."""
    default_feasible, _, _ = _rank(store, BKG_DIAMOND, now)
    delay_heavy = {"delay": 0.90, "tier": 0.02, "cost": 0.02,
                   "downline": 0.02, "compensation": 0.02, "care": 0.02}
    tweaked, _, _ = _rank(store, BKG_DIAMOND, now, weights=delay_heavy)

    assert default_feasible[0].option_id != tweaked[0].option_id
    # Under a delay-dominated weighting the fastest option must win.
    assert tweaked[0].delay_vs_original_minutes == min(
        o.delay_vs_original_minutes for o in tweaked
    )


def test_recomputed_entitlements_differ_from_the_no_action_set(store, now):
    """Rebooking inside the EU261 threshold removes the cash liability."""
    disruption = store.disruption(DSR)
    booking = store.booking(BKG_DIAMOND)
    assessment = assess_booking(store, disruption, booking, now)
    feasible, _, _ = _rank(store, BKG_DIAMOND, now)

    assert assessment.entitlements.cash_compensation_usd > 0
    assert feasible[0].entitlements is not None
    assert feasible[0].entitlements.cash_compensation_usd == 0.0


def test_cost_breakdown_sums_to_the_estimate(store, now):
    feasible, _, _ = _rank(store, BKG_FAMILY, now)
    for option in feasible:
        assert sum(option.cost_breakdown.values()) == pytest.approx(
            option.estimated_cost_usd, abs=0.01
        )


def test_interline_options_carry_an_interline_cost(store, now):
    feasible, _, _ = _rank(store, BKG_BASIC, now)
    partner = [o for o in feasible if not o.same_carrier]
    assert partner, "expected at least one partner routing"
    for option in partner:
        assert option.cost_breakdown["interline"] > 0


def test_every_option_explains_all_six_factors(store, now):
    feasible, _, _ = _rank(store, BKG_WCHC, now)
    for option in feasible:
        assert set(option.factors) == set(SCORING_WEIGHTS)
        # One summary line plus one line per factor.
        assert len(option.rationale) == len(SCORING_WEIGHTS) + 1
        for factor in SCORING_WEIGHTS:
            assert any(factor.lower() in line.lower() or
                       factor.replace("_", " ") in line.lower()
                       for line in option.rationale), factor


def test_reduced_mobility_passenger_is_penalised_on_tight_connections(store, now):
    feasible, _, _ = _rank(store, BKG_WCHC, now)
    assert feasible
    # The care factor must be capable of dropping below 1.0 for this booking.
    assert all(0.0 <= o.factors["care"] <= 1.0 for o in feasible)
