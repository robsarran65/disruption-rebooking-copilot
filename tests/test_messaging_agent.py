"""Passenger copy: channels, grounding, determinism, and the PII boundary."""

from __future__ import annotations

import hashlib

import pytest

from app.llm import MessagesOutput, NarrativeOutput, OfflineProvider, TaskName
from app.models import Channel
from app.services.disruption_engine import assess_booking
from app.services.messaging_agent import (
    build_fact_pack,
    channels_for,
    contact_for,
    draft_messages,
    extract_facts,
)
from app.services.rebooking_planner import rank_options
from conftest import BKG_DIAMOND, BKG_FAMILY, BKG_UMNR, DSR


def _pack(store, booking_id, now, channels=None):
    disruption = store.disruption(DSR)
    booking = store.booking(booking_id)
    assessment = assess_booking(store, disruption, booking, now)
    feasible, _, _ = rank_options(store, disruption, booking, assessment, now)
    return build_fact_pack(
        store=store,
        disruption=disruption,
        booking=booking,
        option=feasible[0] if feasible else None,
        entitlements=assessment.entitlements,
        channels=channels or channels_for(store, booking),
        now=now,
        missed_connection=assessment.missed_connection,
        special_handling=[n.value for n in assessment.special_handling],
    )


# ------------------------------------------------------------------ channels


def test_channels_respect_sms_consent(store):
    """The UMNR passenger has consent_sms=False and must not get an SMS."""
    assert Channel.SMS not in channels_for(store, store.booking(BKG_UMNR))
    assert Channel.SMS in channels_for(store, store.booking(BKG_DIAMOND))


def test_email_is_always_offered(store):
    for booking in store.bookings.values():
        assert Channel.EMAIL in channels_for(store, booking)


def test_preferred_channel_comes_first(store):
    booking = store.booking(BKG_DIAMOND)  # prefers SMS
    assert channels_for(store, booking)[0] is Channel.SMS


# --------------------------------------------------------------- fact pack


def test_fact_pack_contains_no_personal_identifiers(store, now):
    """The model never sees an email, phone, PNR, or loyalty number."""
    import json

    pack = _pack(store, BKG_DIAMOND, now)
    blob = json.dumps(pack)
    passenger = store.passenger(store.booking(BKG_DIAMOND).passenger_ids[0])

    assert passenger.email not in blob
    assert passenger.phone_e164 not in blob
    assert store.booking(BKG_DIAMOND).record_locator not in blob
    assert (passenger.loyalty_number or "@@") not in blob
    assert passenger.last_name not in blob
    # ...but it does get the first name, so the copy can be addressed.
    assert pack["passenger_first_name"] == passenger.first_name


def test_fact_pack_quotes_the_option_entitlements_not_the_no_action_set(store, now):
    """Otherwise the message promises a hotel the plan does not deliver."""
    disruption = store.disruption(DSR)
    booking = store.booking(BKG_DIAMOND)
    assessment = assess_booking(store, disruption, booking, now)
    feasible, _, _ = rank_options(store, disruption, booking, assessment, now)

    assert "hotel_night" in assessment.entitlements.duty_of_care
    pack = _pack(store, BKG_DIAMOND, now)
    assert "hotel_night" not in pack["entitlements"]["items"]
    assert pack["entitlements"]["cash_compensation_usd"] == 0.0
    assert feasible[0].entitlements.cash_compensation_usd == 0.0


def test_contact_details_are_localised():
    assert "the Northstar Air app" == contact_for("en")["app"]
    assert "l'application Northstar Air" == contact_for("fr")["app"]
    assert contact_for("xx") == contact_for("en")


# ---------------------------------------------------------------- rendering


def test_all_requested_channels_are_produced(store, now, provider):
    pack = _pack(store, BKG_DIAMOND, now, channels=[Channel.SMS, Channel.EMAIL, Channel.PUSH])
    messages, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
    assert {m.channel for m in messages} == {Channel.SMS, Channel.EMAIL, Channel.PUSH}


def test_channel_length_budgets_are_respected(store, now, provider):
    for booking_id in store.bookings:
        booking = store.booking(booking_id)
        if all(s.flight_id != store.disruption(DSR).flight_id for s in booking.segments):
            continue
        pack = _pack(store, booking_id, now, channels=[Channel.SMS, Channel.EMAIL, Channel.PUSH])
        messages, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
        for message in messages:
            if message.channel is Channel.SMS:
                assert message.character_count <= 320, message.body
            if message.channel is Channel.PUSH:
                assert message.character_count <= 178, message.body
            if message.channel is Channel.EMAIL:
                assert message.subject and len(message.subject) <= 78


def test_email_states_every_entitlement_that_is_owed(store, now, provider):
    """BKG-0003 is a next-day-ish case; check whatever is owed is stated."""
    pack = _pack(store, BKG_FAMILY, now, channels=[Channel.EMAIL])
    messages, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
    email = messages[0]
    assert set(pack["entitlements"]["items"]) == set(email.entitlements_stated)


def test_message_never_contains_personal_identifiers(store, now, provider):
    for booking_id in (BKG_DIAMOND, BKG_UMNR, BKG_FAMILY):
        booking = store.booking(booking_id)
        pack = _pack(store, booking_id, now)
        messages, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
        for message in messages:
            for passenger in store.passengers_for(booking):
                assert passenger.email not in message.body
                assert passenger.phone_e164 not in message.body
                if passenger.loyalty_number:
                    assert passenger.loyalty_number not in message.body
            assert booking.record_locator not in message.body


def test_preferred_language_is_honoured(store, now, provider):
    """The Delacroix family is francophone."""
    pack = _pack(store, BKG_FAMILY, now, channels=[Channel.EMAIL])
    assert pack["language"] == "fr"
    messages, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
    body = messages[0].body
    assert messages[0].language == "fr"
    assert "Bonjour" in body
    assert "Hello" not in body
    # The English contact strings must not leak into French copy.
    assert "the Northstar Air app" not in body


def test_french_elision_is_correct(store, now, provider):
    pack = _pack(store, BKG_FAMILY, now, channels=[Channel.EMAIL])
    body = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)[0][0].body
    assert "en raison d'un" in body
    assert "en raison de un" not in body


def test_tone_reflects_who_was_at_fault(store, now, provider):
    pack = _pack(store, BKG_DIAMOND, now, channels=[Channel.EMAIL])
    messages, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
    # DSR-001 is carrier-controllable, so the email must apologise.
    assert "sorry" in messages[0].body.lower()


def test_offline_rendering_is_byte_deterministic(store, now, provider):
    pack = _pack(store, BKG_DIAMOND, now)
    first, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
    second, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)

    def digest(messages):
        joined = "|".join(f"{m.channel.value}:{m.subject}:{m.body}" for m in messages)
        return hashlib.sha256(joined.encode()).hexdigest()

    assert digest(first) == digest(second)


def test_facts_referenced_are_extracted(store, now, provider):
    pack = _pack(store, BKG_DIAMOND, now, channels=[Channel.EMAIL])
    messages, _ = draft_messages(provider=provider, plan_id="P1", fact_pack=pack, now=now)
    referenced = set(messages[0].facts_referenced)
    assert pack["original_flight"]["number"] in referenced
    assert pack["new_itinerary"]["legs"][0]["number"] in referenced


def test_extract_facts_finds_flights_codes_and_times():
    facts = set(extract_facts("NX0412 ORD to LHR departing 09:40 UTC"))
    assert {"NX0412", "ORD", "LHR", "09:40"} <= facts


# ----------------------------------------------------------------- provider


def test_offline_provider_is_always_available(provider):
    assert provider.is_available() is True


def test_offline_provider_returns_the_requested_schema(store, now, provider):
    result = provider.run(TaskName.ASSESS_NARRATIVE, {"party_size": 1}, NarrativeOutput)
    assert isinstance(result.parsed, NarrativeOutput)
    assert result.provider == "offline"
    assert result.degraded is False


def test_offline_provider_rejects_a_schema_mismatch(provider):
    with pytest.raises(TypeError, match="expected"):
        provider.run(TaskName.ASSESS_NARRATIVE, {"party_size": 1}, MessagesOutput)


def test_resilient_provider_degrades_instead_of_raising():
    from app.llm import LLMUnavailable, ResilientProvider

    class Broken:
        name = "anthropic"
        model_id = "claude-opus-5"

        def is_available(self) -> bool:
            return True

        def run(self, task, context, schema):
            raise LLMUnavailable("network error reaching the Anthropic API")

    provider = ResilientProvider(Broken(), OfflineProvider())
    result = provider.run(TaskName.ASSESS_NARRATIVE, {"party_size": 2}, NarrativeOutput)

    assert result.degraded is True
    assert "network error" in (result.error or "")
    assert isinstance(result.parsed, NarrativeOutput)


def test_factory_selects_offline_without_credentials(settings):
    from app.llm import get_provider, provider_mode

    provider = get_provider(settings, force_offline=True)
    assert provider_mode(provider) == "offline"
