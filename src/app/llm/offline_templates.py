"""Deterministic renderers used when no API key is present.

These are the default implementation, not a degraded stub. Most people who
open this repo will never set an API key, so the copy here has to stand on its
own - and because it is byte-deterministic for a given input, it is also what
the test suite asserts against.

Every renderer takes the same context dict the live provider receives and
returns the same Pydantic schema, so the two are behaviourally interchangeable.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from .base import DraftedMessage, MessagesOutput, NarrativeOutput

# --------------------------------------------------------------------------
# Localisation
#
# English and French are rendered natively because the seed data contains a
# francophone family. Any other language falls back to English - the live
# provider handles the long tail, and shipping machine-shaped copy in a
# language nobody reviewed would be worse than an honest fallback.
# --------------------------------------------------------------------------

SUPPORTED_LANGUAGES = {"en", "fr"}

CAUSE_PLAIN = {
    "CARRIER_MAINTENANCE": {
        "en": "an aircraft technical issue",
        "fr": "un probleme technique sur l'appareil",
    },
    "CREW": {"en": "a crew availability issue", "fr": "un probleme d'equipage"},
    "WEATHER": {"en": "severe weather", "fr": "des conditions meteorologiques severes"},
    "ATC": {"en": "air traffic control restrictions", "fr": "des restrictions du controle aerien"},
    "SECURITY": {"en": "a security requirement", "fr": "une exigence de securite"},
    "BIRD_STRIKE": {"en": "a bird strike", "fr": "une collision aviaire"},
}

DISRUPTION_VERB = {
    "CANCELLATION": {"en": "has been cancelled", "fr": "a ete annule"},
    "DELAY": {"en": "is delayed", "fr": "est retarde"},
    "DIVERSION": {"en": "has been diverted", "fr": "a ete deroute"},
    "MISCONNECT": {"en": "will no longer connect", "fr": "ne permettra plus la correspondance"},
    "DOWNGAUGE": {"en": "is operating with fewer seats", "fr": "opere avec moins de sieges"},
}

ENTITLEMENT_SENTENCE = {
    "meal_voucher": {
        "en": "A meal voucher is available for you at the airport.",
        "fr": "Un bon repas est a votre disposition a l'aeroport.",
    },
    "hotel_night": {
        "en": "Overnight hotel accommodation has been arranged for you.",
        "fr": "Un hebergement a l'hotel a ete organise pour la nuit.",
    },
    "ground_transport": {
        "en": "Ground transport to and from the hotel is included.",
        "fr": "Le transport vers l'hotel et retour est inclus.",
    },
    "comms": {
        "en": "Reasonable communication costs can be reimbursed.",
        "fr": "Les frais de communication raisonnables peuvent etre rembourses.",
    },
}

MONTHS = {
    "en": [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ],
    "fr": [
        "janvier", "fevrier", "mars", "avril", "mai", "juin",
        "juillet", "aout", "septembre", "octobre", "novembre", "decembre",
    ],
}


def _lang(context: dict[str, Any]) -> str:
    lang = str(context.get("language", "en")).lower()[:2]
    return lang if lang in SUPPORTED_LANGUAGES else "en"


def _when(iso: str, lang: str) -> str:
    """'09:40 UTC on 9 August' - explicit about the timezone, always."""
    moment = datetime.fromisoformat(iso)
    month = MONTHS[lang][moment.month - 1]
    if lang == "fr":
        return f"{moment:%H:%M} UTC le {moment.day} {month}"
    return f"{moment:%H:%M} UTC on {moment.day} {month}"


def _duration(minutes: int, lang: str) -> str:
    hours, mins = divmod(max(0, int(minutes)), 60)
    if lang == "fr":
        if hours and mins:
            return f"{hours} h {mins:02d}"
        return f"{hours} heures" if hours else f"{mins} minutes"
    if hours and mins:
        return f"{hours}h{mins:02d}m"
    return f"{hours} hours" if hours else f"{mins} minutes"


def _leg_phrase(leg: dict[str, Any], lang: str) -> str:
    dep = _when(leg["departure_utc"], lang)
    arr = _when(leg["arrival_utc"], lang)
    if lang == "fr":
        return (
            f"{leg['number']} {leg['origin']} - {leg['destination']}, "
            f"depart {dep}, arrivee {arr}"
        )
    return (
        f"{leg['number']} {leg['origin']} to {leg['destination']}, "
        f"departing {dep} and arriving {arr}"
    )


def _tone_for(context: dict[str, Any]) -> str:
    itinerary = context.get("new_itinerary") or {}
    if itinerary.get("minutes_until_departure", 999) < 180:
        return "urgent"
    if context.get("disruption", {}).get("carrier_controllable"):
        return "apologetic_direct"
    return "reassuring"


# --------------------------------------------------------------------------
# Narrative (internal, ops-facing)
# --------------------------------------------------------------------------


def render_narrative(context: dict[str, Any]) -> NarrativeOutput:
    disruption = context.get("disruption", {})
    flight = context.get("original_flight", {})
    party = context.get("party_size", 1)
    needs: list[str] = context.get("special_handling", [])
    entitlements = context.get("entitlements", {})

    pax_word = "passenger" if party == 1 else "passengers"
    controllable = (
        "carrier-controllable" if disruption.get("carrier_controllable") else "extraordinary"
    )
    cause = str(disruption.get("cause", "an operational issue")).replace("_", " ").lower()

    sentences = [
        f"{flight.get('number', 'This flight')} "
        f"{flight.get('origin', '')}-{flight.get('destination', '')} "
        f"{str(disruption.get('type', 'DISRUPTION')).lower().replace('_', ' ')} "
        f"({cause}, {controllable}), displacing {party} {pax_word} on this PNR."
    ]

    if context.get("missed_connection"):
        sentences.append(
            "The delay breaks a downline connection, so the booking needs "
            "reaccommodation on both legs rather than a single-segment swap."
        )

    if needs:
        sentences.append(
            f"Special handling required: {', '.join(needs)} - this constrains "
            "which reroutes are permissible."
        )

    cash = float(entitlements.get("cash_compensation_usd", 0.0) or 0.0)
    if cash > 0:
        sentences.append(
            f"Regulatory exposure under {entitlements.get('regime', 'the applicable regime')} "
            f"is ${cash:,.2f} if the booking is not reaccommodated inside the "
            "compensation threshold."
        )
    else:
        sentences.append(
            "No cash compensation is currently in scope; duty of care applies."
        )

    risks: list[str] = []
    if "UMNR" in needs:
        risks.append("unaccompanied minor - overnight reaccommodation prohibited")
    if any(n in needs for n in ("WCHC", "WCHR")):
        risks.append("reduced-mobility passenger - tight connections unsuitable")
    if party >= 4:
        risks.append(f"party of {party} must be seated together")
    if cash >= 500:
        risks.append(f"compensation exposure ${cash:,.0f}")

    return NarrativeOutput(situation_summary=" ".join(sentences), key_risks=risks[:3])


# --------------------------------------------------------------------------
# Passenger messaging
# --------------------------------------------------------------------------


def _itinerary_summary(context: dict[str, Any], lang: str) -> str:
    itinerary = context.get("new_itinerary") or {}
    legs = itinerary.get("legs", [])
    if not legs:
        return (
            "Nous recherchons actuellement une solution de reacheminement."
            if lang == "fr"
            else "We are still sourcing an alternative for you."
        )
    return "; ".join(_leg_phrase(leg, lang) for leg in legs)


def _short_itinerary(context: dict[str, Any], lang: str) -> str:
    itinerary = context.get("new_itinerary") or {}
    legs = itinerary.get("legs", [])
    if not legs:
        return "TBC"
    first = legs[0]
    last = legs[-1]
    dep = datetime.fromisoformat(first["departure_utc"])
    joiner = "a" if lang == "fr" else "at"
    if len(legs) == 1:
        return f"{first['number']} {joiner} {dep:%H:%M} UTC"
    prefix = "des" if lang == "fr" else "from"
    return f"{first['number']}/{last['number']} {prefix} {dep:%H:%M} UTC"


def _elide(preposition: str, following: str, lang: str) -> str:
    """French 'de' + vowel -> "d'". Avoids 'en raison de un probleme'."""
    if lang == "fr" and preposition == "de" and following[:1].lower() in "aeiouyh":
        return f"d'{following}"
    return f"{preposition} {following}"


def _render_sms(context: dict[str, Any], lang: str) -> DraftedMessage:
    flight = context.get("original_flight", {})
    disruption = context.get("disruption", {})
    verb = DISRUPTION_VERB.get(str(disruption.get("type")), {}).get(
        lang, "is disrupted" if lang == "en" else "est perturbe"
    )
    itinerary = _short_itinerary(context, lang)
    contact = context.get("contact", {})

    if lang == "fr":
        body = (
            f"Northstar Air : votre vol {flight.get('number')} "
            f"{flight.get('origin')}-{flight.get('destination')} {verb}. "
            f"Vous etes reachemine sur {itinerary}. "
            f"Details et bons dans {contact.get('app', 'l application Northstar Air')}."
        )
    else:
        body = (
            f"Northstar Air: your flight {flight.get('number')} "
            f"{flight.get('origin')}-{flight.get('destination')} {verb}. "
            f"You are rebooked on {itinerary}. "
            f"Full details and vouchers in {contact.get('app', 'the Northstar Air app')}."
        )

    return DraftedMessage(
        channel="SMS", subject=None, body=body, tone=_tone_for(context), entitlements_stated=[]
    )


def _render_push(context: dict[str, Any], lang: str) -> DraftedMessage:
    flight = context.get("original_flight", {})
    itinerary = _short_itinerary(context, lang)
    if lang == "fr":
        body = (
            f"{flight.get('number')} {verb_fr(context)}. "
            f"Nouveau vol : {itinerary}. Touchez pour les details."
        )
    else:
        body = (
            f"{flight.get('number')} {verb_en(context)}. "
            f"You're rebooked on {itinerary}. Tap for details."
        )
    return DraftedMessage(
        channel="PUSH", subject=None, body=body, tone=_tone_for(context), entitlements_stated=[]
    )


def verb_en(context: dict[str, Any]) -> str:
    return DISRUPTION_VERB.get(str(context.get("disruption", {}).get("type")), {}).get(
        "en", "is disrupted"
    )


def verb_fr(context: dict[str, Any]) -> str:
    return DISRUPTION_VERB.get(str(context.get("disruption", {}).get("type")), {}).get(
        "fr", "est perturbe"
    )


def _render_email(context: dict[str, Any], lang: str) -> DraftedMessage:
    name = context.get("passenger_first_name", "traveller")
    flight = context.get("original_flight", {})
    disruption = context.get("disruption", {})
    itinerary_cfg = context.get("new_itinerary") or {}
    entitlements = context.get("entitlements", {})
    contact = context.get("contact", {})

    cause = CAUSE_PLAIN.get(str(disruption.get("cause")), {}).get(
        lang, "an operational issue" if lang == "en" else "un probleme operationnel"
    )
    controllable = bool(disruption.get("carrier_controllable"))
    verb = DISRUPTION_VERB.get(str(disruption.get("type")), {}).get(
        lang, "is disrupted" if lang == "en" else "est perturbe"
    )
    delay = int(itinerary_cfg.get("arrival_delay_minutes", 0) or 0)
    stated: list[str] = []
    paragraphs: list[str] = []

    if lang == "fr":
        subject = (
            f"{flight.get('number')} {flight.get('origin')}-{flight.get('destination')} : "
            "votre nouveau vol"
        )
        paragraphs.append(f"Bonjour {name},")
        because = f"en raison {_elide('de', cause, lang)}"
        if controllable:
            paragraphs.append(
                f"Nous sommes sincerement desoles : votre vol {flight.get('number')} "
                f"{flight.get('origin')}-{flight.get('destination')} {verb} {because}. "
                "La responsabilite nous en revient et nous avons deja reserve une "
                "solution pour vous."
            )
        else:
            paragraphs.append(
                f"Votre vol {flight.get('number')} {flight.get('origin')}-"
                f"{flight.get('destination')} {verb} {because}. Cette situation "
                "echappe a notre controle, mais nous avons deja reserve une "
                "solution pour vous."
            )
        paragraphs.append(f"Votre nouvel itineraire : {_itinerary_summary(context, lang)}.")
        if delay > 0:
            paragraphs.append(
                f"Vous arriverez avec environ {_duration(delay, lang)} de retard "
                "par rapport a l'horaire initial."
            )
        if itinerary_cfg.get("cabin_changed"):
            paragraphs.append(
                f"Votre cabine passe a {itinerary_cfg.get('cabin')}. Toute difference "
                "tarifaire sera traitee automatiquement."
            )
        for item in entitlements.get("items", []):
            sentence = ENTITLEMENT_SENTENCE.get(item, {}).get(lang)
            if sentence:
                paragraphs.append(sentence)
                stated.append(item)
        paragraphs.append(
            f"Si cet itineraire ne vous convient pas, contactez-nous via "
            f"{contact.get('app', 'l application Northstar Air')} ou "
            f"{contact.get('desk', 'un comptoir Northstar Air')} et nous "
            "examinerons les autres options."
        )
        paragraphs.append("Avec toutes nos excuses,\nService clientele Northstar Air")
    else:
        subject = (
            f"{flight.get('number')} {flight.get('origin')}-{flight.get('destination')}: "
            "your new flight details"
        )
        paragraphs.append(f"Hello {name},")
        if controllable:
            paragraphs.append(
                f"We're sorry - your flight {flight.get('number')} "
                f"{flight.get('origin')}-{flight.get('destination')} {verb} because of "
                f"{cause}. That was within our control, and we've already booked you "
                "onto an alternative."
            )
        else:
            paragraphs.append(
                f"Your flight {flight.get('number')} {flight.get('origin')}-"
                f"{flight.get('destination')} {verb} because of {cause}. That was "
                "outside our control, but we've already booked you onto an alternative."
            )
        paragraphs.append(f"Your new itinerary: {_itinerary_summary(context, lang)}.")
        if delay > 0:
            paragraphs.append(
                f"That gets you in about {_duration(delay, lang)} later than "
                "originally scheduled."
            )
        if itinerary_cfg.get("cabin_changed"):
            paragraphs.append(
                f"Your cabin changes to {itinerary_cfg.get('cabin')}. Any fare "
                "difference is handled automatically - you don't need to do anything."
            )
        for item in entitlements.get("items", []):
            sentence = ENTITLEMENT_SENTENCE.get(item, {}).get(lang)
            if sentence:
                paragraphs.append(sentence)
                stated.append(item)
        paragraphs.append(
            f"If this itinerary doesn't work for you, reach us through "
            f"{contact.get('app', 'the Northstar Air app')} or "
            f"{contact.get('desk', 'any Northstar Air service desk')} and we'll "
            "look at the other options with you."
        )
        paragraphs.append("With apologies,\nNorthstar Air Customer Care")

    return DraftedMessage(
        channel="EMAIL",
        subject=subject,
        body="\n\n".join(paragraphs),
        tone=_tone_for(context),
        entitlements_stated=stated,
    )


RENDERERS = {
    "SMS": _render_sms,
    "PUSH": _render_push,
    "EMAIL": _render_email,
}


def render_messages(context: dict[str, Any]) -> MessagesOutput:
    lang = _lang(context)
    channels = context.get("channels") or ["EMAIL"]
    return MessagesOutput(
        messages=[RENDERERS[channel](context, lang) for channel in channels if channel in RENDERERS]
    )


def render_repaired_messages(context: dict[str, Any]) -> MessagesOutput:
    """Offline repair path.

    The deterministic renderers cannot produce a guardrail violation in the
    first place - they only emit approved entitlement sentences and never
    invent a number - so a repair request means an upstream fact was wrong,
    and re-rendering from the corrected facts is the right response.
    """
    return render_messages(context)


OFFLINE_RENDERERS = {
    "assess_narrative": render_narrative,
    "draft_messages": render_messages,
    "repair_messages": render_repaired_messages,
}
