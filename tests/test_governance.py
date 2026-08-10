"""Guardrails, escalation rules, PII redaction, and the audit hash chain."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from app.audit import AuditLog, pseudonym, redact, redact_text
from app.models import Channel, Entitlements, PassengerMessage, RiskLevel
from app.services import governance as gov

NOW = datetime(2026, 8, 8, 19, 30, tzinfo=UTC)

ALLOWED_FACTS = {"NX0412", "NX0418", "ORD", "LHR", "22:30", "00:45", "08:40"}


def message(body: str, channel: Channel = Channel.EMAIL, **kwargs) -> PassengerMessage:
    defaults = dict(
        message_id="MSG-1",
        plan_id="PLAN-1",
        channel=channel,
        language="en",
        subject="Your new flight details" if channel is Channel.EMAIL else None,
        body=body,
        character_count=len(body),
        entitlements_stated=[],
        facts_referenced=[],
        generated_at=NOW,
    )
    defaults.update(kwargs)
    return PassengerMessage(**defaults)


def entitlements(**kwargs) -> Entitlements:
    defaults = dict(
        regime="EU261",
        distance_band="LONG",
        cash_compensation_usd=0.0,
        duty_of_care=[],
        policy_version="2026.08-demo",
    )
    defaults.update(kwargs)
    return Entitlements(**defaults)


# --------------------------------------------------------- promise denylist


@pytest.mark.parametrize(
    "body",
    [
        "We guarantee you will be on the next flight.",
        "You will receive a full refund immediately.",
        "We will pay for everything.",
        "A free hotel has been booked at no charge.",
    ],
)
def test_unapproved_promises_are_blocked(store, body):
    check = gov.check_no_unapproved_promises(store.policy, message(body), entitlements())
    assert check.passed is False
    assert check.severity == "BLOCK"
    assert check.evidence


def test_invented_monetary_figures_are_blocked(store):
    check = gov.check_no_unapproved_promises(
        store.policy, message("You are due $2,000 in compensation."), entitlements()
    )
    assert check.passed is False
    assert any("$2,000" in e for e in check.evidence)


def test_the_computed_compensation_amount_is_allowed(store):
    ent = entitlements(cash_compensation_usd=648.00)
    check = gov.check_no_unapproved_promises(
        store.policy, message("Compensation of $648.00 has been approved."), ent
    )
    assert check.passed is True


def test_clean_copy_passes(store):
    check = gov.check_no_unapproved_promises(
        store.policy,
        message("Your flight NX0412 has been cancelled and you are rebooked on NX0418."),
        entitlements(),
    )
    assert check.passed is True


# ------------------------------------------------------------- entitlements


def test_overclaimed_entitlement_is_blocked(store):
    check = gov.check_entitlements_match_policy(
        store.policy,
        message("...", entitlements_stated=["hotel_night"]),
        entitlements(duty_of_care=["meal_voucher"]),
    )
    assert check.passed is False
    assert check.severity == "BLOCK"
    assert "hotel_night" in check.evidence


def test_omitted_entitlement_is_only_a_warning(store):
    check = gov.check_entitlements_match_policy(
        store.policy,
        message("...", entitlements_stated=[]),
        entitlements(duty_of_care=["meal_voucher"]),
    )
    assert check.passed is False
    assert check.severity == "WARN"


# --------------------------------------------------------------- grounding


def test_hallucinated_flight_number_is_blocked():
    check = gov.check_flight_facts_grounded(
        message("You are rebooked on NX9999 departing 03:15."), ALLOWED_FACTS
    )
    assert check.passed is False
    assert "NX9999" in check.evidence
    assert "03:15" in check.evidence


def test_grounded_copy_passes():
    check = gov.check_flight_facts_grounded(
        message("NX0412 ORD to LHR is cancelled; you are on NX0418 at 00:45."), ALLOWED_FACTS
    )
    assert check.passed is True


def test_utc_is_not_mistaken_for_an_airport_code():
    check = gov.check_flight_facts_grounded(message("Departing 00:45 UTC."), ALLOWED_FACTS)
    assert check.passed is True


def test_the_regulation_name_is_not_mistaken_for_a_flight_number():
    """EU261 is two letters and three digits - the same shape as NX0412."""
    check = gov.check_flight_facts_grounded(
        message("Under EU261 you may be entitled to assistance."), ALLOWED_FACTS
    )
    assert check.passed is True, check.evidence


# --------------------------------------------------------------------- PII


def test_loyalty_number_in_a_message_is_blocked():
    check = gov.check_no_pii_leak(message("Your account NX8842119 has been credited."))
    assert check.passed is False


def test_record_locator_in_a_message_is_blocked():
    check = gov.check_no_pii_leak(message("Quote booking K7X2QM when you call."))
    assert check.passed is False


def test_flight_numbers_are_not_mistaken_for_record_locators():
    """Both are six characters of letters and digits - the regex must not confuse them."""
    check = gov.check_no_pii_leak(
        message("NX0412 is cancelled; you are rebooked on NX0418 via PT9010.")
    )
    assert check.passed is True, check.evidence


def test_email_and_phone_are_blocked_on_sms_but_tolerated_on_email():
    body = "Contact a.b@example.com or +15551234567."
    assert gov.check_no_pii_leak(message(body, Channel.SMS)).passed is False
    assert gov.check_no_pii_leak(message(body, Channel.EMAIL)).passed is True


# ------------------------------------------------------------ other checks


def test_channel_limits_warn_then_block(store):
    assert gov.check_channel_limits(store.policy, message("x" * 100, Channel.SMS)).passed is True
    warn = gov.check_channel_limits(store.policy, message("x" * 400, Channel.SMS))
    assert warn.passed is False and warn.severity == "WARN"
    block = gov.check_channel_limits(store.policy, message("x" * 600, Channel.SMS))
    assert block.passed is False and block.severity == "BLOCK"


def test_missing_apology_on_a_controllable_disruption_warns(store):
    check = gov.check_tone_and_language(
        store.policy,
        message("Your flight was cancelled. You are rebooked."),
        is_carrier_controllable=True,
        expected_language="en",
    )
    assert check.passed is False


def test_blame_language_is_flagged(store):
    check = gov.check_tone_and_language(
        store.policy,
        message("We are sorry, but you failed to check in on time."),
        is_carrier_controllable=True,
        expected_language="en",
    )
    assert check.passed is False


@pytest.mark.parametrize(
    "body",
    [
        "We are sorry. Your flight was cancelled.",
        "Nous sommes sincèrement désolés : votre vol a été annulé.",  # accented
        "Nous sommes sincerement desoles : votre vol a ete annule.",  # ASCII
        "Nous vous prions de nous excuser pour ce désagrément.",
        "Wir bedauern die Unannehmlichkeiten.",
    ],
)
def test_apology_is_recognised_across_languages_and_accents(store, body):
    """A live model writes proper accents; the renderer writes ASCII."""
    check = gov.check_tone_and_language(
        store.policy,
        message(body),
        is_carrier_controllable=True,
        expected_language="en",
    )
    assert check.passed is True, check.evidence


def test_legal_advice_is_flagged(store):
    check = gov.check_no_legal_advice(
        store.policy, message("You are entitled to sue the airline.")
    )
    assert check.passed is False


# --------------------------------------------------------------- escalation


def _passengers(store, booking_id):
    return store.passengers_for(store.booking(booking_id))


def test_unaccompanied_minor_escalates(store, settings):
    reasons = gov.escalation_reasons(
        thresholds=settings.thresholds,
        booking=store.booking("BKG-0002"),
        passengers=_passengers(store, "BKG-0002"),
        option=None,
        entitlements=entitlements(),
        confidence=0.9,
        checks=[],
        degraded=False,
    )
    assert any("Unaccompanied minor" in r for r in reasons)


def test_wchc_passenger_escalates(store, settings):
    reasons = gov.escalation_reasons(
        thresholds=settings.thresholds,
        booking=store.booking("BKG-0004"),
        passengers=_passengers(store, "BKG-0004"),
        option=None,
        entitlements=entitlements(),
        confidence=0.9,
        checks=[],
        degraded=False,
    )
    assert any("wheelchair" in r.lower() for r in reasons)


def test_high_compensation_escalates(store, settings):
    reasons = gov.escalation_reasons(
        thresholds=settings.thresholds,
        booking=store.booking("BKG-0001"),
        passengers=_passengers(store, "BKG-0001"),
        option=None,
        entitlements=entitlements(cash_compensation_usd=648.0),
        confidence=0.9,
        checks=[],
        degraded=False,
    )
    assert any("Compensation exposure" in r for r in reasons)


def test_low_confidence_escalates(store, settings):
    reasons = gov.escalation_reasons(
        thresholds=settings.thresholds,
        booking=store.booking("BKG-0001"),
        passengers=_passengers(store, "BKG-0001"),
        option=None,
        entitlements=entitlements(),
        confidence=0.10,
        checks=[],
        degraded=False,
    )
    assert any("Confidence" in r for r in reasons)


def test_a_routine_booking_does_not_escalate(store, settings):
    reasons = gov.escalation_reasons(
        thresholds=settings.thresholds,
        booking=store.booking("BKG-0006"),
        passengers=_passengers(store, "BKG-0006"),
        option=None,
        entitlements=entitlements(),
        confidence=0.9,
        checks=[],
        degraded=False,
    )
    # ``option=None`` is itself an escalation reason; that is the only one.
    assert reasons == ["No feasible reaccommodation was found."]


def test_risk_level_mapping(store, settings):
    high = gov.build_verdict(
        plan_id="P", policy_version="v", thresholds=settings.thresholds,
        checks=[], reasons=["something"], confidence=0.9, option=None,
        entitlements=entitlements(), now=NOW,
    )
    assert high.risk_level is RiskLevel.HIGH and high.auto_escalate is True

    medium = gov.build_verdict(
        plan_id="P", policy_version="v", thresholds=settings.thresholds,
        checks=[], reasons=[], confidence=0.9, option=None,
        entitlements=entitlements(cash_compensation_usd=200.0), now=NOW,
    )
    assert medium.risk_level is RiskLevel.MEDIUM

    low = gov.build_verdict(
        plan_id="P", policy_version="v", thresholds=settings.thresholds,
        checks=[], reasons=[], confidence=0.9, option=None,
        entitlements=entitlements(), now=NOW,
    )
    assert low.risk_level is RiskLevel.LOW
    assert low.requires_human_approval is True  # always, in this demo


# ---------------------------------------------------------------- redaction


def test_redaction_masks_each_identifier_type():
    assert redact_text("amara.osei@example.com") == "a****@e*****.com"
    assert redact_text("+15551234567").startswith("+1555")
    assert "example" not in redact_text("amara.osei@example.com").replace("e*****", "")
    assert redact_text("NX8842119") == "[loyalty-redacted]"
    assert redact_text("K7X2QM") == "[pnr-redacted]"
    assert redact_text("1979-03-14") == "[dob-redacted]"


def test_redaction_is_idempotent():
    once = redact_text("amara.osei@example.com and +15551234567 and K7X2QM")
    assert redact_text(once) == once


def test_redaction_recurses_and_pseudonymises_passenger_ids():
    payload = {
        "passenger_id": "PAX-0001",
        "passenger_ids": ["PAX-0001", "PAX-0002"],
        "email": "a.b@example.com",
        "nested": [{"phone_e164": "+15551234567"}],
    }
    out = redact(payload)
    assert out["passenger_id"] == pseudonym("PAX-0001")
    assert out["passenger_ids"][0] == pseudonym("PAX-0001")
    assert "@example.com" not in json.dumps(out)


def test_pseudonym_is_stable_and_non_reversible():
    assert pseudonym("PAX-0001") == pseudonym("PAX-0001")
    assert pseudonym("PAX-0001") != pseudonym("PAX-0002")
    assert "PAX-0001" not in pseudonym("PAX-0001")


# --------------------------------------------------------------- hash chain


def _write(log: AuditLog, count: int) -> None:
    for i in range(count):
        log.append(node=f"node_{i}", action="ok", actor="system:agent", plan_id="P1")


def test_chain_verifies_after_writes(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    _write(log, 5)
    result = log.verify()
    assert result.valid is True
    assert result.events == 5
    assert log.verify_persisted().valid is True


def test_sequences_are_contiguous_and_hashes_link(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    _write(log, 3)
    events = log.entries()
    assert [e.sequence for e in events] == [1, 2, 3]
    assert events[0].prev_hash == "0" * 64
    assert events[1].prev_hash == events[0].hash
    assert events[2].prev_hash == events[1].hash


def test_reopened_log_continues_the_persisted_chain(tmp_path):
    path = tmp_path / "a.jsonl"
    original = AuditLog(path)
    _write(original, 2)

    reopened = AuditLog(path)
    reopened.append(node="node_2", action="ok", actor="system:agent", plan_id="P1")

    assert [event.sequence for event in reopened.entries()] == [1, 2, 3]
    assert reopened.entries()[-1].prev_hash == original.entries()[-1].hash
    assert reopened.verify().valid is True
    assert reopened.verify_persisted().valid is True


def test_editing_a_stored_event_is_detected_at_the_right_sequence(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path)
    _write(log, 5)
    assert log.verify_persisted().valid is True

    lines = path.read_text(encoding="utf-8").splitlines()
    payload = json.loads(lines[2])
    payload["action"] = "tampered"
    lines[2] = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = log.verify_persisted()
    assert result.valid is False
    assert result.broken_at == 3
    assert "altered" in result.detail


def test_deleting_an_event_is_detected(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path)
    _write(log, 5)
    lines = path.read_text(encoding="utf-8").splitlines()
    del lines[1]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = log.verify_persisted()
    assert result.valid is False
    assert result.broken_at == 2


def test_corrupt_json_is_reported_not_raised(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path)
    _write(log, 2)
    path.write_text(path.read_text(encoding="utf-8") + "{not json\n", encoding="utf-8")
    result = log.verify_persisted()
    assert result.valid is False
    assert "not valid JSON" in result.detail


def test_audit_payloads_are_redacted_before_they_are_written(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path)
    log.append(
        node="draft_messages",
        action="ok",
        actor="system:agent",
        inputs={"email": "amara.osei@example.com", "passenger_id": "PAX-0001"},
        outputs={"summary": "contact +15551234567"},
    )
    written = path.read_text(encoding="utf-8")
    assert "amara.osei@example.com" not in written
    assert "PAX-0001" not in written
    assert "+15551234567" not in written
    assert pseudonym("PAX-0001") in written
