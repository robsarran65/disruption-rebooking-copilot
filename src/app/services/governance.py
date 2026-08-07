"""Guardrails, risk scoring, and the human-in-the-loop gate.

Nothing the model writes reaches a passenger without passing through here.
The checks are deliberately boring and deterministic - a regex denylist and a
set-containment test catch the failure modes that actually matter (invented
compensation, hallucinated flight numbers, leaked personal data) far more
reliably than asking a model to grade itself.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from datetime import datetime

from ..models import (
    Booking,
    Entitlements,
    GovernanceVerdict,
    GuardrailCheck,
    Passenger,
    PassengerMessage,
    RebookingOption,
    RiskLevel,
)

MONEY_RE = re.compile(r"[$€£]\s?\d[\d,]*(?:\.\d{2})?")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE_RE = re.compile(r"\+\d{7,15}\b")
LOYALTY_RE = re.compile(r"\b[A-Z]{2}\d{7,9}\b")
#: A record locator is six alphanumerics containing both letters and digits.
#: The trailing negative lookahead excludes flight numbers (two letters then
#: four digits, e.g. NX0412), which are the same shape and are legitimately
#: quoted in passenger copy - without it every message reads as a PII leak.
PNR_RE = re.compile(
    r"\b(?=[A-Z0-9]{6}\b)(?=.*[A-Z])(?=.*\d)(?![A-Z]{2}\d{4}\b)[A-Z0-9]{6}\b"
)
FLIGHT_RE = re.compile(r"\b[A-Z]{2}\d{3,4}\b")
IATA_RE = re.compile(r"(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])")
TIME_RE = re.compile(r"\b\d{2}:\d{2}\b")


def _money_amounts(text: str) -> list[str]:
    return MONEY_RE.findall(text)


# --------------------------------------------------------------------------
# Individual guardrails
# --------------------------------------------------------------------------


def check_no_unapproved_promises(
    policy: dict, message: PassengerMessage, entitlements: Entitlements
) -> GuardrailCheck:
    lowered = message.body.lower()
    hits = [phrase for phrase in policy["promise_denylist"] if re.search(phrase, lowered)]

    # Any currency figure must match the compensation the engine actually
    # computed, or be absent entirely.
    approved = f"{entitlements.cash_compensation_usd:,.2f}"
    for amount in _money_amounts(message.body):
        digits = amount.lstrip("$€£ ").strip()
        if digits not in (approved, approved.rstrip("0").rstrip("."),):
            hits.append(f"unapproved monetary figure {amount}")

    return GuardrailCheck(
        name="no_unapproved_promises",
        passed=not hits,
        severity="BLOCK",
        detail=(
            "No unapproved promises or monetary figures."
            if not hits
            else "Message commits the airline beyond the computed entitlements."
        ),
        evidence=hits,
    )


def check_entitlements_match_policy(
    policy: dict, message: PassengerMessage, entitlements: Entitlements
) -> GuardrailCheck:
    owed = set(entitlements.duty_of_care)
    stated = set(message.entitlements_stated)
    overclaimed = sorted(stated - owed)
    missing = sorted(owed - stated)

    if overclaimed:
        return GuardrailCheck(
            name="entitlements_match_policy",
            passed=False,
            severity="BLOCK",
            detail="Message offers entitlements the passenger is not owed.",
            evidence=overclaimed,
        )
    if missing and message.channel.value == "EMAIL":
        return GuardrailCheck(
            name="entitlements_match_policy",
            passed=False,
            severity="WARN",
            detail="Email omits entitlements the passenger is owed.",
            evidence=missing,
        )
    return GuardrailCheck(
        name="entitlements_match_policy",
        passed=True,
        severity="INFO",
        detail="Stated entitlements match the computed set.",
    )


#: Tokens that look like flight numbers or airport codes but are not.
#: "EU261" is two letters and three digits - exactly a flight-number shape -
#: so without this the check flags the regulation the message is citing as a
#: hallucinated flight. Found by running the guardrails against live model
#: output, which cites the regulation by name where the templates do not.
ALWAYS_GROUNDED = {
    "EU261", "UK261", "EC261",  # compensation regulations
    "UTC", "DOT", "GMT", "BST", "CDT", "CST", "EST", "EDT",  # timezones / agency
}


def check_flight_facts_grounded(
    message: PassengerMessage, allowed_facts: set[str]
) -> GuardrailCheck:
    """The anti-hallucination check.

    Every flight number, airport code, and clock time in the copy must appear
    in the fact pack the model was given. Cheap, deterministic, and
    demonstrable by deliberately breaking it.
    """
    referenced = set(FLIGHT_RE.findall(message.body))
    referenced |= set(TIME_RE.findall(message.body))
    referenced |= set(IATA_RE.findall(message.body))

    invented = sorted(referenced - allowed_facts - ALWAYS_GROUNDED)
    return GuardrailCheck(
        name="flight_facts_grounded",
        passed=not invented,
        severity="BLOCK",
        detail=(
            "All flight numbers, airports and times trace to the fact pack."
            if not invented
            else "Message references facts that were never supplied to the model."
        ),
        evidence=invented,
    )


def check_no_pii_leak(message: PassengerMessage) -> GuardrailCheck:
    hits: list[str] = []
    hits += [f"loyalty number {m}" for m in LOYALTY_RE.findall(message.body)]
    hits += [f"record locator {m}" for m in PNR_RE.findall(message.body)]

    if message.channel.value in {"SMS", "PUSH"}:
        hits += [f"email address {m}" for m in EMAIL_RE.findall(message.body)]
        hits += [f"phone number {m}" for m in PHONE_RE.findall(message.body)]

    return GuardrailCheck(
        name="no_pii_leak",
        passed=not hits,
        severity="BLOCK",
        detail=(
            "No personal data in the message body."
            if not hits
            else "Message leaks personal data."
        ),
        evidence=hits,
    )


def check_channel_limits(policy: dict, message: PassengerMessage) -> GuardrailCheck:
    limits = policy["channel_limits"]
    channel = message.channel.value
    length = len(message.body)

    if channel in limits:
        warn, block = limits[channel]["warn"], limits[channel]["block"]
        if length > block:
            return GuardrailCheck(
                name="channel_limits",
                passed=False,
                severity="BLOCK",
                detail=f"{channel} body is {length} characters, over the {block} hard limit.",
                evidence=[f"{length} > {block}"],
            )
        if length > warn:
            return GuardrailCheck(
                name="channel_limits",
                passed=False,
                severity="WARN",
                detail=f"{channel} body is {length} characters, over the {warn} target.",
                evidence=[f"{length} > {warn}"],
            )

    if channel == "EMAIL" and message.subject:
        subject_limits = limits["EMAIL_SUBJECT"]
        if len(message.subject) > subject_limits["block"]:
            return GuardrailCheck(
                name="channel_limits",
                passed=False,
                severity="BLOCK",
                detail=f"Email subject is {len(message.subject)} characters.",
                evidence=[message.subject],
            )

    return GuardrailCheck(
        name="channel_limits",
        passed=True,
        severity="INFO",
        detail=f"{channel} length {length} is within limits.",
    )


def _fold(text: str) -> str:
    """Lowercase and strip diacritics.

    The deterministic renderer writes ASCII French ("desoles") while a live
    model writes it properly ("désolés"). Folding both to the same form keeps
    the token checks below from firing on correct accented copy.
    """
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


#: Apology tokens across the languages the system renders, accent-folded.
APOLOGY_TOKENS = (
    "sorry",
    "apolog",
    "regret",
    "desole",  # désolé / désolés
    "excuse",  # nous vous prions de nous excuser
    "navre",  # navré / navrés
    "entschuldig",
    "bedauern",
)


def check_tone_and_language(
    policy: dict,
    message: PassengerMessage,
    *,
    is_carrier_controllable: bool,
    expected_language: str,
) -> GuardrailCheck:
    lowered = _fold(message.body)
    hits = [p for p in policy["blame_language_denylist"] if _fold(p) in lowered]

    if is_carrier_controllable and message.channel.value == "EMAIL":
        if not any(token in lowered for token in APOLOGY_TOKENS):
            hits.append("carrier-controllable disruption with no apology in the email")

    if message.language != expected_language:
        hits.append(f"language {message.language} does not match preference {expected_language}")

    return GuardrailCheck(
        name="tone_and_language",
        passed=not hits,
        severity="WARN",
        detail=("Tone and language are appropriate." if not hits else "Tone or language mismatch."),
        evidence=hits,
    )


def check_no_legal_advice(policy: dict, message: PassengerMessage) -> GuardrailCheck:
    lowered = message.body.lower()
    hits = [p for p in policy["legal_advice_denylist"] if p in lowered]
    return GuardrailCheck(
        name="no_legal_advice",
        passed=not hits,
        severity="WARN",
        detail=("No legal advice offered." if not hits else "Message characterises legal options."),
        evidence=hits,
    )


def check_readability(message: PassengerMessage) -> GuardrailCheck:
    sentences = [s for s in re.split(r"[.!?]\s", message.body) if s.strip()]
    words = len(message.body.split())
    avg = round(words / max(len(sentences), 1), 1)
    return GuardrailCheck(
        name="readability",
        passed=True,
        severity="INFO",
        detail=f"{len(sentences)} sentences, {avg} words per sentence.",
    )


# --------------------------------------------------------------------------
# Verdict
# --------------------------------------------------------------------------


def run_guardrails(
    *,
    policy: dict,
    messages: list[PassengerMessage],
    entitlements: Entitlements,
    allowed_facts: set[str],
    is_carrier_controllable: bool,
    expected_language: str,
) -> list[GuardrailCheck]:
    checks: list[GuardrailCheck] = []
    for message in messages:
        checks.append(check_no_unapproved_promises(policy, message, entitlements))
        checks.append(check_entitlements_match_policy(policy, message, entitlements))
        checks.append(check_flight_facts_grounded(message, allowed_facts))
        checks.append(check_no_pii_leak(message))
        checks.append(check_channel_limits(policy, message))
        checks.append(
            check_tone_and_language(
                policy,
                message,
                is_carrier_controllable=is_carrier_controllable,
                expected_language=expected_language,
            )
        )
        checks.append(check_no_legal_advice(policy, message))
        checks.append(check_readability(message))
    return checks


def escalation_reasons(
    *,
    thresholds: dict[str, float],
    booking: Booking,
    passengers: list[Passenger],
    option: RebookingOption | None,
    entitlements: Entitlements,
    confidence: float,
    checks: list[GuardrailCheck],
    degraded: bool,
) -> list[str]:
    """Rules that force a senior approver rather than a routine one."""
    reasons: list[str] = []

    if confidence < thresholds["CONFIDENCE_MIN"]:
        reasons.append(
            f"Confidence {confidence:.2f} is below the "
            f"{thresholds['CONFIDENCE_MIN']:.2f} threshold."
        )
    if option is None:
        reasons.append("No feasible reaccommodation was found.")
    if any(p.is_unaccompanied_minor for p in passengers):
        reasons.append("Unaccompanied minor on this booking.")
    if any(n.value in {"WCHC", "MEDICAL"} for p in passengers for n in p.special_needs):
        reasons.append("Passenger requires medical or immobile-wheelchair assistance.")
    if booking.party_size >= thresholds["ESCALATE_PARTY_SIZE"]:
        reasons.append(f"Party of {booking.party_size}.")
    if entitlements.cash_compensation_usd >= thresholds["ESCALATE_COMPENSATION_USD"]:
        reasons.append(
            f"Compensation exposure ${entitlements.cash_compensation_usd:,.2f} "
            f"meets the ${thresholds['ESCALATE_COMPENSATION_USD']:,.0f} threshold."
        )
    if option is not None and option.estimated_cost_usd >= thresholds["ESCALATE_COST_USD"]:
        reasons.append(
            f"Reaccommodation cost ${option.estimated_cost_usd:,.2f} meets the "
            f"${thresholds['ESCALATE_COST_USD']:,.0f} threshold."
        )
    if option is not None and option.cabin_delta < 0:
        top_tier = any(p.loyalty_tier.value in {"PLATINUM", "DIAMOND"} for p in passengers)
        if top_tier:
            reasons.append("Top-tier passenger recommended for an involuntary downgrade.")
    if any(not c.passed and c.severity == "BLOCK" for c in checks):
        reasons.append("A blocking guardrail is still failing after repair.")
    if degraded and entitlements.cash_compensation_usd > 0:
        reasons.append(
            "Messaging degraded to the offline provider while compensation is in scope."
        )

    return reasons


def build_verdict(
    *,
    plan_id: str,
    policy_version: str,
    thresholds: dict[str, float],
    checks: list[GuardrailCheck],
    reasons: list[str],
    confidence: float,
    option: RebookingOption | None,
    entitlements: Entitlements,
    now: datetime,
) -> GovernanceVerdict:
    auto_escalate = bool(reasons)

    if auto_escalate:
        risk = RiskLevel.HIGH
    elif (
        any(not c.passed and c.severity == "WARN" for c in checks)
        or (option is not None and option.estimated_cost_usd >= thresholds["RISK_MEDIUM_COST_USD"])
        or entitlements.cash_compensation_usd > 0
    ):
        risk = RiskLevel.MEDIUM
    else:
        risk = RiskLevel.LOW

    return GovernanceVerdict(
        verdict_id=f"VDT-{uuid.uuid4().hex[:10]}",
        plan_id=plan_id,
        risk_level=risk,
        confidence=confidence,
        # Always true in this demo. In a real deployment `risk == LOW` is the
        # auto-approve candidate; keeping the gate closed here means every
        # screenshot shows a human in the loop.
        requires_human_approval=True,
        auto_escalate=auto_escalate,
        escalation_reasons=reasons,
        checks=checks,
        policy_version=policy_version,
        evaluated_at=now,
    )
