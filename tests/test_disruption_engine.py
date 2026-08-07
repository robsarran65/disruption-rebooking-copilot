"""Impact assessment, misconnect detection, entitlements, and triage order."""

from __future__ import annotations

import pytest

from app.services.disruption_engine import (
    assess_booking,
    assess_disruption,
    detect_misconnect,
    disruption_totals,
    priority_score,
    severity_for,
)
from app.services.entitlements import care_cost_usd, compute_entitlements, distance_band
from conftest import BKG_BASIC, BKG_DIAMOND, BKG_UMNR, BKG_WCHC, DSR


def test_identifies_exactly_the_bookings_on_the_disrupted_flight(store, now):
    assessments = assess_disruption(store, store.disruption(DSR), now)
    assert {a.booking_id for a in assessments} == {
        "BKG-0001", "BKG-0002", "BKG-0003", "BKG-0004", "BKG-0005", "BKG-0006",
    }


def test_totals_match_the_individual_assessments(store, now):
    assessments = assess_disruption(store, store.disruption(DSR), now)
    totals = disruption_totals(assessments)
    assert totals["bookings_affected"] == len(assessments)
    assert totals["passengers_affected"] == sum(a.party_size for a in assessments)


def test_downline_misconnect_is_detected(store, now):
    """BKG-0004 has an onward LHR-AMS leg that a cancellation breaks."""
    assessment = assess_booking(
        store, store.disruption(DSR), store.booking(BKG_WCHC), now
    )
    assert assessment.missed_connection is True
    assert assessment.downline_segments_at_risk
    assert assessment.misconnect_risk == 1.0


def test_single_segment_booking_has_no_misconnect(store, now):
    assessment = assess_booking(
        store, store.disruption(DSR), store.booking(BKG_DIAMOND), now
    )
    assert assessment.missed_connection is False
    assert assessment.downline_segments_at_risk == []


def test_misconnect_boundary_is_the_station_mct(store):
    """A connection is missed exactly when the remaining gap drops below MCT."""
    booking = store.booking(BKG_WCHC)
    first, second = booking.segments[0], booking.segments[1]
    gap = int((second.scheduled_departure - first.scheduled_arrival).total_seconds() / 60)
    mct = first.min_connect_time_minutes or store.min_connect_time(first.destination)

    just_ok, _, _ = detect_misconnect(store, booking, first.flight_id, gap - mct)
    just_missed, _, _ = detect_misconnect(store, booking, first.flight_id, gap - mct + 1)
    assert just_ok is False
    assert just_missed is True


def test_priority_puts_duty_of_care_above_loyalty(store, now):
    """A 12-year-old travelling alone outranks a Diamond flyer for a scarce seat."""
    assessments = {a.booking_id: a for a in assess_disruption(store, store.disruption(DSR), now)}
    assert assessments[BKG_UMNR].priority_score > assessments[BKG_DIAMOND].priority_score
    # ...and the WCHC passenger with a broken connection outranks everyone.
    assert assessments[BKG_WCHC].priority_score == max(
        a.priority_score for a in assessments.values()
    )


def test_priority_is_ordered_and_deterministic(store, now):
    first = assess_disruption(store, store.disruption(DSR), now)
    second = assess_disruption(store, store.disruption(DSR), now)
    scores = [a.priority_score for a in first]
    assert scores == sorted(scores, reverse=True)
    assert [a.booking_id for a in first] == [a.booking_id for a in second]


def test_basic_fare_no_status_ranks_last(store, now):
    assessments = assess_disruption(store, store.disruption(DSR), now)
    assert assessments[-1].booking_id == BKG_BASIC


# ---------------------------------------------------------------- entitlements


def test_eu261_long_haul_pays_600_eur_when_controllable(store):
    booking = store.booking(BKG_DIAMOND)  # EU jurisdiction
    ent = compute_entitlements(
        policy=store.policy,
        booking=booking,
        great_circle_km=store.great_circle_km("ORD", "LHR"),
        delay_minutes=600,
        is_carrier_controllable=True,
        overnight_required=False,
    )
    assert ent.regime == "EU261"
    assert ent.distance_band == "LONG"
    assert ent.cash_compensation_usd == pytest.approx(600 * 1.08, rel=1e-3)
    assert any("Art.7(1)" in r for r in ent.reasoning)


def test_weather_extinguishes_cash_compensation_but_not_care(store):
    booking = store.booking(BKG_DIAMOND)
    ent = compute_entitlements(
        policy=store.policy,
        booking=booking,
        great_circle_km=store.great_circle_km("ORD", "LHR"),
        delay_minutes=600,
        is_carrier_controllable=False,
        overnight_required=True,
    )
    assert ent.cash_compensation_usd == 0.0
    assert "hotel_night" in ent.duty_of_care
    assert any("Art.5(3)" in r for r in ent.reasoning)


def test_delay_below_threshold_pays_nothing(store):
    ent = compute_entitlements(
        policy=store.policy,
        booking=store.booking(BKG_DIAMOND),
        great_circle_km=store.great_circle_km("ORD", "LHR"),
        delay_minutes=120,
        is_carrier_controllable=True,
        overnight_required=False,
    )
    assert ent.cash_compensation_usd == 0.0
    assert "meal_voucher" not in ent.duty_of_care


def test_article_7_2_halves_long_haul_under_four_hours(store):
    kwargs = dict(
        policy=store.policy,
        booking=store.booking(BKG_DIAMOND),
        great_circle_km=store.great_circle_km("ORD", "LHR"),
        is_carrier_controllable=True,
        overnight_required=False,
    )
    reduced = compute_entitlements(delay_minutes=200, **kwargs)
    full = compute_entitlements(delay_minutes=300, **kwargs)
    assert reduced.cash_compensation_usd == pytest.approx(full.cash_compensation_usd / 2)
    assert any("Art.7(2)" in r for r in reduced.reasoning)


def test_compensation_scales_with_party_size(store):
    kwargs = dict(
        policy=store.policy,
        great_circle_km=store.great_circle_km("ORD", "LHR"),
        delay_minutes=600,
        is_carrier_controllable=True,
        overnight_required=False,
    )
    single = compute_entitlements(booking=store.booking(BKG_DIAMOND), **kwargs)
    family = compute_entitlements(booking=store.booking("BKG-0003"), **kwargs)
    assert family.cash_compensation_usd == pytest.approx(single.cash_compensation_usd * 4)


def test_us_jurisdiction_uses_dot_refund_exposure_not_eu261(store):
    ent = compute_entitlements(
        policy=store.policy,
        booking=store.booking(BKG_BASIC),  # US jurisdiction
        great_circle_km=store.great_circle_km("ORD", "LHR"),
        delay_minutes=600,
        is_carrier_controllable=True,
        overnight_required=False,
    )
    assert ent.regime == "DOT"
    assert ent.refund_eligible is True
    assert ent.cash_compensation_usd == pytest.approx(615.00 * 0.35)
    assert "no statutory cash compensation" in " ".join(ent.reasoning)


def test_hotel_only_when_overnight(store):
    kwargs = dict(
        policy=store.policy,
        booking=store.booking(BKG_DIAMOND),
        great_circle_km=1000,
        delay_minutes=240,
        is_carrier_controllable=True,
    )
    same_day = compute_entitlements(overnight_required=False, **kwargs)
    assert "hotel_night" not in same_day.duty_of_care
    overnight = compute_entitlements(overnight_required=True, **kwargs)
    assert "hotel_night" in overnight.duty_of_care
    assert "ground_transport" in overnight.duty_of_care


def test_distance_bands(store):
    policy = store.policy
    assert distance_band(policy, 900) == "SHORT"
    assert distance_band(policy, 1500) == "SHORT"
    assert distance_band(policy, 1501) == "MEDIUM"
    assert distance_band(policy, 3500) == "MEDIUM"
    assert distance_band(policy, 3501) == "LONG"


def test_care_cost_rounds_rooms_up(store):
    from app.models import Entitlements

    ent = Entitlements(
        regime="EU261",
        distance_band="LONG",
        duty_of_care=["meal_voucher", "hotel_night", "ground_transport"],
        policy_version=store.policy_version,
    )
    # 3 passengers at 2 per room = 2 rooms.
    cost = care_cost_usd(store.policy, ent, party_size=3)
    assert cost == pytest.approx(18 * 3 + 165 * 2 + 40)


def test_entitlements_always_cite_the_policy_version(store):
    ent = compute_entitlements(
        policy=store.policy,
        booking=store.booking(BKG_DIAMOND),
        great_circle_km=6344,
        delay_minutes=600,
        is_carrier_controllable=True,
        overnight_required=False,
    )
    assert ent.policy_version == store.policy_version
    assert ent.reasoning


# ------------------------------------------------------------------- severity


@pytest.mark.parametrize(
    "minutes,party,needs,expected",
    [
        (30, 1, False, "LOW"),
        (200, 1, False, "MEDIUM"),
        (400, 1, False, "HIGH"),
        (60, 4, False, "HIGH"),
        (400, 1, True, "SEVERE"),
        (800, 1, False, "SEVERE"),
    ],
)
def test_severity_thresholds(minutes, party, needs, expected):
    assert severity_for(minutes, party, needs) == expected


def test_special_handling_is_surfaced(store, now):
    assessment = assess_booking(store, store.disruption(DSR), store.booking(BKG_UMNR), now)
    assert any(n.value == "UMNR" for n in assessment.special_handling)
    assert any("naccompanied minor" in note for note in assessment.notes)


def test_priority_score_is_bounded(store, now):
    booking = store.booking(BKG_WCHC)
    score = priority_score(
        booking=booking,
        passengers=store.passengers_for(booking),
        hours_disrupted=99.0,
        missed_connection=True,
    )
    assert 0.0 <= score <= 100.0
