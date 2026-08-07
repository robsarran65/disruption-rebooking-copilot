"""The one test that actually calls Anthropic.

Skipped unless ``ANTHROPIC_API_KEY`` is set, so CI needs no secrets - but it
exists so the live path is not *silently* untested. Without it, the offline
suite could stay green while the real provider was broken.

Run it with:  ANTHROPIC_API_KEY=sk-... pytest -m live
"""

from __future__ import annotations

import os
from datetime import UTC

import pytest

from app.llm import MessagesOutput, NarrativeOutput, TaskName

pytestmark = pytest.mark.live

requires_key = pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY is not set; the live provider path is not exercised",
)


@pytest.fixture
def live_provider():
    from app.config import Settings
    from app.llm.anthropic_provider import AnthropicProvider

    return AnthropicProvider(Settings().anthropic_model)


@requires_key
def test_narrative_round_trips_the_schema(live_provider):
    result = live_provider.run(
        TaskName.ASSESS_NARRATIVE,
        {
            "original_flight": {"number": "NX0412", "origin": "ORD", "destination": "LHR"},
            "disruption": {
                "type": "CANCELLATION",
                "cause": "CARRIER_MAINTENANCE",
                "carrier_controllable": True,
            },
            "party_size": 4,
            "missed_connection": False,
            "special_handling": ["INFANT_IN_ARMS"],
            "entitlements": {
                "regime": "EU261",
                "cash_compensation_usd": 2592.0,
                "items": ["meal_voucher", "hotel_night"],
            },
        },
        NarrativeOutput,
    )
    assert isinstance(result.parsed, NarrativeOutput)
    assert result.parsed.situation_summary.strip()
    assert result.provider == "anthropic"
    assert result.degraded is False
    assert result.input_tokens and result.input_tokens > 0


@requires_key
def test_messages_round_trip_and_respect_the_channel_contract(live_provider):
    result = live_provider.run(
        TaskName.DRAFT_MESSAGES,
        {
            "channels": ["SMS", "EMAIL"],
            "language": "en",
            "passenger_first_name": "Amara",
            "party_size": 1,
            "carrier": "Northstar Air",
            "original_flight": {
                "number": "NX0412",
                "origin": "ORD",
                "destination": "LHR",
                "origin_city": "Chicago",
                "destination_city": "London",
                "scheduled_departure_utc": "2026-08-08T22:30:00+00:00",
            },
            "disruption": {
                "type": "CANCELLATION",
                "cause": "CARRIER_MAINTENANCE",
                "carrier_controllable": True,
            },
            "new_itinerary": {
                "legs": [
                    {
                        "number": "NX0418",
                        "origin": "ORD",
                        "destination": "LHR",
                        "departure_utc": "2026-08-09T00:45:00+00:00",
                        "arrival_utc": "2026-08-09T08:40:00+00:00",
                        "operated_by": "NX",
                    }
                ],
                "cabin": "BUSINESS",
                "cabin_changed": False,
                "arrival_delay_minutes": 130,
                "connections": 0,
                "minutes_until_departure": 315,
            },
            "entitlements": {
                "items": ["meal_voucher"],
                "regime": "EU261",
                "cash_compensation_usd": 0.0,
            },
            "contact": {"app": "the Northstar Air app", "desk": "any Northstar Air service desk"},
        },
        MessagesOutput,
    )
    assert isinstance(result.parsed, MessagesOutput)
    channels = {m.channel.upper() for m in result.parsed.messages}
    assert {"SMS", "EMAIL"} <= channels

    sms = next(m for m in result.parsed.messages if m.channel.upper() == "SMS")
    assert len(sms.body) <= 480, "SMS exceeded even the hard channel limit"


@requires_key
def test_live_output_passes_the_same_guardrails_as_offline_output(live_provider):
    """The guardrails are not tuned to the deterministic renderer."""
    from datetime import datetime

    from app.models import Channel, Entitlements, PassengerMessage
    from app.services import governance as gov
    from app.store import get_store

    store = get_store()
    fact_pack = {
        "channels": ["EMAIL"],
        "language": "en",
        "passenger_first_name": "Amara",
        "party_size": 1,
        "carrier": "Northstar Air",
        "original_flight": {
            "number": "NX0412", "origin": "ORD", "destination": "LHR",
            "origin_city": "Chicago", "destination_city": "London",
            "scheduled_departure_utc": "2026-08-08T22:30:00+00:00",
        },
        "disruption": {
            "type": "CANCELLATION", "cause": "CARRIER_MAINTENANCE",
            "carrier_controllable": True,
        },
        "new_itinerary": {
            "legs": [{
                "number": "NX0418", "origin": "ORD", "destination": "LHR",
                "departure_utc": "2026-08-09T00:45:00+00:00",
                "arrival_utc": "2026-08-09T08:40:00+00:00", "operated_by": "NX",
            }],
            "cabin": "BUSINESS", "cabin_changed": False,
            "arrival_delay_minutes": 130, "connections": 0,
            "minutes_until_departure": 315,
        },
        "entitlements": {"items": ["meal_voucher"], "regime": "EU261",
                         "cash_compensation_usd": 0.0},
        "contact": {"app": "the Northstar Air app", "desk": "any service desk"},
    }

    result = live_provider.run(TaskName.DRAFT_MESSAGES, fact_pack, MessagesOutput)
    drafted = next(m for m in result.parsed.messages if m.channel.upper() == "EMAIL")

    now = datetime.now(UTC)
    message = PassengerMessage(
        message_id="MSG-live", plan_id="PLAN-live", channel=Channel.EMAIL,
        language="en", subject=drafted.subject, body=drafted.body,
        character_count=len(drafted.body), entitlements_stated=drafted.entitlements_stated,
        generated_at=now,
    )

    from app.agent.nodes import _allowed_facts

    checks = gov.run_guardrails(
        policy=store.policy,
        messages=[message],
        entitlements=Entitlements(
            regime="EU261", distance_band="LONG", duty_of_care=["meal_voucher"],
            policy_version=store.policy_version,
        ),
        allowed_facts=_allowed_facts(fact_pack),
        is_carrier_controllable=True,
        expected_language="en",
    )
    blocking = [c for c in checks if not c.passed and c.severity == "BLOCK"]
    assert not blocking, [f"{c.name}: {c.evidence}" for c in blocking]
