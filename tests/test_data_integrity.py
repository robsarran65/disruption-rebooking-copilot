"""The seed data must satisfy the models and cross-reference cleanly.

These are cheap and catch the class of bug that otherwise surfaces as a
confusing failure three layers up.
"""

from __future__ import annotations

import pytest

from app.models import CABIN_ORDER


def test_every_file_parses_into_its_model(store):
    counts = store.counts()
    assert counts["airports"] > 0
    assert counts["flights"] > 0
    assert counts["passengers"] > 0
    assert counts["bookings"] > 0
    assert counts["disruptions"] > 0


def test_every_segment_references_a_real_flight(store):
    for booking in store.bookings.values():
        for segment in booking.segments:
            assert segment.flight_id in store.flights, (
                f"{booking.booking_id} references unknown flight {segment.flight_id}"
            )


def test_every_booking_references_real_passengers(store):
    for booking in store.bookings.values():
        for passenger_id in booking.passenger_ids:
            assert passenger_id in store.passengers


def test_party_size_matches_passenger_count(store):
    for booking in store.bookings.values():
        assert booking.party_size == len(booking.passenger_ids), booking.booking_id


def test_every_disruption_references_a_real_flight(store):
    for disruption in store.disruptions.values():
        assert disruption.flight_id in store.flights


def test_every_airport_code_in_use_is_defined(store):
    for flight in store.flights.values():
        assert flight.origin in store.airports, flight.flight_id
        assert flight.destination in store.airports, flight.flight_id


def test_seats_never_exceed_capacity(store):
    for flight in store.flights.values():
        for cabin in CABIN_ORDER:
            assert flight.seats_for(cabin) <= flight.capacity.get(cabin, 0), flight.flight_id


def test_no_negative_fares_and_all_datetimes_are_aware(store):
    for booking in store.bookings.values():
        assert booking.fare_paid_usd >= 0
        for segment in booking.segments:
            assert segment.scheduled_departure.tzinfo is not None
            assert segment.scheduled_arrival.tzinfo is not None
    for flight in store.flights.values():
        assert flight.scheduled_departure.tzinfo is not None
        assert flight.scheduled_arrival.tzinfo is not None
        assert flight.scheduled_arrival > flight.scheduled_departure, flight.flight_id


def test_great_circle_is_symmetric_and_sane(store):
    ord_lhr = store.great_circle_km("ORD", "LHR")
    lhr_ord = store.great_circle_km("LHR", "ORD")
    assert ord_lhr == lhr_ord
    # Chicago to London is roughly 6,300 km.
    assert 6000 < ord_lhr < 6700


def test_policy_has_the_keys_the_services_read(store):
    policy = store.policy
    for key in (
        "policy_version",
        "eu261",
        "dot",
        "duty_of_care",
        "cost_constants",
        "min_connect_times",
        "interline_partners",
        "umnr",
        "promise_denylist",
        "channel_limits",
    ):
        assert key in policy, f"policy.json is missing {key}"
    assert policy["min_connect_times"]["DEFAULT"] > 0
    assert "not legal advice" in policy["disclaimer"].lower()


def test_the_disruption_scenario_actually_contains_contention(store, now):
    """DSR-001 must displace more economy passengers than there are seats.

    If this ever stops being true the demo silently loses the behaviour it
    exists to show, so it is asserted rather than assumed.
    """
    from datetime import timedelta

    from app.models import CabinClass

    disruption = store.disruption("DSR-001")
    bookings = store.bookings_for_disruption(disruption)
    economy_pax = sum(b.party_size for b in bookings if b.cabin is CabinClass.ECONOMY)

    # Everything ORD-LHR arriving within 12h of the original arrival.
    original_arrival = store.flight(disruption.flight_id).scheduled_arrival
    cutoff = original_arrival + timedelta(hours=12)
    same_day_seats = sum(
        f.seats_for(CabinClass.ECONOMY)
        for f in store.flights.values()
        if f.origin == "ORD"
        and f.destination == "LHR"
        and f.status.value == "SCHEDULED"
        and f.scheduled_arrival <= cutoff
    )

    assert economy_pax > same_day_seats, (
        f"{economy_pax} displaced economy passengers vs {same_day_seats} near-term "
        "economy seats - the scenario no longer creates contention"
    )


@pytest.mark.parametrize(
    "booking_id,expected",
    [
        ("BKG-0002", "UMNR"),
        ("BKG-0004", "WCHC"),
    ],
)
def test_hard_cases_are_present(store, booking_id, expected):
    booking = store.booking(booking_id)
    needs = {n.value for p in store.passengers_for(booking) for n in p.special_needs}
    assert expected in needs
