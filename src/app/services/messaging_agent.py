"""Passenger messaging.

The important design point is what this module hands the model: a **fact
pack**, already redacted and already computed. The model never sees an email
address, a phone number, a PNR, or a loyalty number, and it never sees a raw
booking object it could mine for numbers to invent with. It gets first name,
flight identifiers, times, cabin, and an explicit list of approved entitlement
keys - and nothing else.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from ..llm import LLMProvider, MessagesOutput, TaskName
from ..models import (
    Booking,
    Channel,
    Disruption,
    Entitlements,
    Flight,
    PassengerMessage,
    RebookingOption,
)
from ..store import Store

CARRIER_NAME = "Northstar Air"

#: Localised so French copy does not end up saying "via the Northstar Air app".
CONTACT_BY_LANGUAGE: dict[str, dict[str, str]] = {
    "en": {
        "app": f"the {CARRIER_NAME} app",
        "desk": f"any {CARRIER_NAME} service desk",
    },
    "fr": {
        "app": f"l'application {CARRIER_NAME}",
        "desk": f"un comptoir {CARRIER_NAME}",
    },
}


def contact_for(language: str) -> dict[str, str]:
    return CONTACT_BY_LANGUAGE.get(language[:2].lower(), CONTACT_BY_LANGUAGE["en"])


def channels_for(store: Store, booking: Booking) -> list[Channel]:
    """Which channels this booking has actually consented to.

    EMAIL always; PUSH and SMS only where the lead passenger opted in. SMS
    additionally requires explicit consent, which is a real regulatory
    constraint and a cheap way to show the system respects one.
    """
    lead = store.passenger(booking.passenger_ids[0])
    channels = [Channel.EMAIL]
    if lead.consent_sms:
        channels.insert(0, Channel.SMS)
    if lead.preferred_channel == Channel.PUSH or lead.preferred_channel == Channel.SMS:
        channels.append(Channel.PUSH)
    # Preferred channel first, order otherwise stable.
    channels.sort(key=lambda c: (c != lead.preferred_channel, c.value))
    return channels


def build_fact_pack(
    *,
    store: Store,
    disruption: Disruption,
    booking: Booking,
    option: RebookingOption | None,
    entitlements: Entitlements,
    channels: list[Channel],
    now: datetime,
    missed_connection: bool = False,
    special_handling: list[str] | None = None,
) -> dict[str, Any]:
    """Everything the model is allowed to know, and nothing more.

    ``entitlements`` is the *no-action* assessment. When an option has been
    chosen we quote the entitlements recomputed for that option instead:
    getting the passenger home the same day removes the hotel, and rebooking
    inside the EU261 threshold removes the cash liability. Quoting the
    no-action set here would promise care the plan does not deliver.
    """
    effective = option.entitlements if option and option.entitlements else entitlements
    lead = store.passenger(booking.passenger_ids[0])
    disrupted: Flight = store.flight(disruption.flight_id)
    origin_airport = store.airports.get(disrupted.origin)
    dest_airport = store.airports.get(disrupted.destination)

    legs: list[dict[str, Any]] = []
    if option is not None:
        for segment in option.segments:
            flight = store.flight(segment.flight_id)
            legs.append(
                {
                    "number": f"{flight.carrier}{flight.flight_number}",
                    "origin": flight.origin,
                    "destination": flight.destination,
                    "departure_utc": flight.scheduled_departure.isoformat(),
                    "arrival_utc": flight.scheduled_arrival.isoformat(),
                    "operated_by": flight.operating_carrier,
                }
            )

    minutes_until_departure = (
        int((option.first_departure - now).total_seconds() // 60) if option else 10_000
    )

    return {
        "channels": [c.value for c in channels],
        "language": lead.preferred_language,
        "passenger_first_name": lead.first_name,
        "party_size": booking.party_size,
        "carrier": CARRIER_NAME,
        "original_flight": {
            "number": f"{disrupted.carrier}{disrupted.flight_number}",
            "origin": disrupted.origin,
            "destination": disrupted.destination,
            "origin_city": origin_airport.city if origin_airport else disrupted.origin,
            "destination_city": dest_airport.city if dest_airport else disrupted.destination,
            "scheduled_departure_utc": disrupted.scheduled_departure.isoformat(),
        },
        "disruption": {
            "type": disruption.type.value,
            "cause": disruption.cause.value,
            "carrier_controllable": disruption.is_carrier_controllable,
        },
        "missed_connection": missed_connection,
        "special_handling": special_handling or [],
        "new_itinerary": (
            {
                "legs": legs,
                "cabin": option.cabin.value,
                "cabin_changed": option.cabin_delta != 0,
                "arrival_delay_minutes": option.delay_vs_original_minutes,
                "connections": option.connections,
                "minutes_until_departure": minutes_until_departure,
            }
            if option
            else {}
        ),
        "entitlements": {
            "items": list(effective.duty_of_care),
            "regime": effective.regime,
            "cash_compensation_usd": effective.cash_compensation_usd,
        },
        "contact": contact_for(lead.preferred_language),
    }


def extract_facts(body: str) -> list[str]:
    """Flight numbers, airport codes, and times mentioned in the copy.

    Feeds the ``flight_facts_grounded`` guardrail - the anti-hallucination
    check. Kept here rather than in governance so the extraction rule sits
    next to the code that generates the text it parses.
    """
    import re

    facts: list[str] = []
    facts += re.findall(r"\b[A-Z]{2}\d{3,4}\b", body)
    facts += re.findall(r"\b\d{2}:\d{2}\b", body)
    # Airport codes: three capitals, but only where they look like a code
    # rather than an acronym inside a sentence.
    facts += re.findall(r"(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])", body)
    return sorted(set(facts))


def draft_messages(
    *,
    provider: LLMProvider,
    plan_id: str,
    fact_pack: dict[str, Any],
    now: datetime,
    violations: list[str] | None = None,
) -> tuple[list[PassengerMessage], Any]:
    """Generate per-channel copy. Returns ``(messages, llm_result)``.

    Passing ``violations`` switches to the repair task, which re-drafts with
    the compliance failures appended to the prompt.
    """
    task = TaskName.REPAIR_MESSAGES if violations else TaskName.DRAFT_MESSAGES
    context = dict(fact_pack)
    if violations:
        context["violations"] = violations

    result = provider.run(task, context, MessagesOutput)
    output: MessagesOutput = result.parsed  # type: ignore[assignment]

    messages: list[PassengerMessage] = []
    for drafted in output.messages:
        try:
            channel = Channel(drafted.channel.upper())
        except ValueError:
            continue  # a model that invents a channel simply loses that message
        messages.append(
            PassengerMessage(
                message_id=f"MSG-{uuid.uuid4().hex[:10]}",
                plan_id=plan_id,
                channel=channel,
                language=str(fact_pack.get("language", "en")),
                subject=drafted.subject if channel is Channel.EMAIL else None,
                body=drafted.body,
                character_count=len(drafted.body),
                tone=drafted.tone,  # type: ignore[arg-type]
                entitlements_stated=list(drafted.entitlements_stated),
                facts_referenced=extract_facts(drafted.body),
                generated_by=result.model,
                generated_at=now,
            )
        )

    return messages, result
