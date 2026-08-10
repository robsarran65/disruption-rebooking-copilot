"""Tamper-evident audit trail and PII redaction.

Two responsibilities that belong together because they share one rule: nothing
reaches the log un-redacted, and nothing in the log can be changed afterwards
without it being detectable.

The chain is ``hash_n = sha256(hash_{n-1} + canonical_json(event_n - hash))``.
Editing any stored line changes its hash, which breaks the link to every
event after it, so ``verify`` reports the exact sequence where the trail was
altered. That is cheap to implement and it demonstrates in about six lines
what "auditable" actually has to mean.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import AuditEvent, ChainVerification

GENESIS_HASH = "0" * 64

# --------------------------------------------------------------------------
# Redaction
# --------------------------------------------------------------------------

EMAIL_RE = re.compile(r"\b([\w.+-])[\w.+-]*@([\w-])[\w-]*(\.[\w.]+)\b")
PHONE_RE = re.compile(r"\+(\d{4})\d{2,10}(\d{3})\b")
#: Excludes flight numbers (two letters, four digits) which share the shape.
PNR_RE = re.compile(
    r"\b(?=[A-Z0-9]{6}\b)(?=.*[A-Z])(?=.*\d)(?![A-Z]{2}\d{4}\b)[A-Z0-9]{6}\b"
)
LOYALTY_RE = re.compile(r"\b[A-Z]{2}\d{7,9}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
DOB_RE = re.compile(r"\b(19|20)\d{2}-\d{2}-\d{2}\b")

#: Field names whose values are replaced wholesale rather than pattern-matched.
SENSITIVE_KEYS = {
    "email",
    "phone_e164",
    "phone",
    "loyalty_number",
    "date_of_birth",
    "dob",
    "record_locator",
    "last_name",
    "authorization_token",
    "api_key",
}


def redact_text(value: str) -> str:
    """Mask PII patterns in free text. Idempotent - masked output re-masks to itself."""
    value = EMAIL_RE.sub(lambda m: f"{m.group(1)}****@{m.group(2)}*****{m.group(3)}", value)
    value = PHONE_RE.sub(lambda m: f"+{m.group(1)}****{m.group(2)}", value)
    value = CARD_RE.sub("[card-redacted]", value)
    value = LOYALTY_RE.sub("[loyalty-redacted]", value)
    value = PNR_RE.sub("[pnr-redacted]", value)
    value = DOB_RE.sub("[dob-redacted]", value)
    return value


def pseudonym(passenger_id: str) -> str:
    """Stable join key across events without exposing the real identifier."""
    digest = hashlib.sha256(passenger_id.encode("utf-8")).hexdigest()[:8]
    return f"pax_{digest}"


def redact(value: Any) -> Any:
    """Recursively redact a structure before it is logged or sent to a model.

    Called at exactly two boundaries: before anything reaches the LLM, and
    before anything reaches the audit log.
    """
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in SENSITIVE_KEYS and isinstance(item, str):
                looks_contactable = "@" in item or item.startswith("+")
                out[key] = redact_text(item) if looks_contactable else "[redacted]"
            elif key in {"passenger_id", "passenger_ids"}:
                out[key] = (
                    [pseudonym(v) for v in item]
                    if isinstance(item, list)
                    else pseudonym(str(item))
                )
            else:
                out[key] = redact(item)
        return out
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


# --------------------------------------------------------------------------
# Hash chain
# --------------------------------------------------------------------------


def canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_hash(prev_hash: str, event_payload: dict[str, Any]) -> str:
    body = {k: v for k, v in event_payload.items() if k != "hash"}
    return hashlib.sha256((prev_hash + canonical_json(body)).encode("utf-8")).hexdigest()


class AuditLog:
    """Append-only, hash-chained. In-memory list mirrored to a JSONL sink."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._events: list[AuditEvent] = []
        # The exact dicts that were hashed. Re-serialising the Pydantic models
        # instead would drift - pydantic renders UTC as "…Z" while
        # datetime.isoformat() renders "…+00:00", which changes the hash.
        self._payloads: list[dict[str, Any]] = []
        self._load_persisted()

    def _load_persisted(self) -> None:
        """Restore the JSONL history so a restarted process extends its chain."""
        if self.path is None or not self.path.exists():
            return

        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                event = AuditEvent(**payload)
            except (json.JSONDecodeError, ValueError, TypeError):
                # Verification reports malformed persisted content. Do not
                # discard the valid prefix or overwrite the append-only file.
                break
            self._payloads.append(payload)
            self._events.append(event)

    # ------------------------------------------------------------- writing

    @property
    def last_hash(self) -> str:
        return str(self._payloads[-1]["hash"]) if self._payloads else GENESIS_HASH

    def append(
        self,
        *,
        node: str,
        action: str,
        actor: str,
        plan_id: str | None = None,
        disruption_id: str | None = None,
        booking_id: str | None = None,
        provider: str = "none",
        model_used: str = "",
        request_id: str | None = None,
        latency_ms: int = 0,
        token_usage: dict[str, int] | None = None,
        confidence: float | None = None,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> AuditEvent:
        inputs_redacted = redact(inputs or {})
        outputs_redacted = redact(outputs or {})
        prev_hash = self.last_hash

        payload: dict[str, Any] = {
            "event_id": f"AUD-{uuid.uuid4().hex[:12]}",
            "sequence": len(self._payloads) + 1,
            "timestamp": (timestamp or datetime.now(UTC)).isoformat(),
            "plan_id": plan_id,
            "disruption_id": disruption_id,
            "booking_id": booking_id,
            "node": node,
            "action": action,
            "actor": actor,
            "provider": provider,
            "model_used": model_used,
            "request_id": request_id,
            "latency_ms": latency_ms,
            "token_usage": token_usage,
            "confidence": confidence,
            "inputs_redacted": inputs_redacted,
            "outputs_redacted": outputs_redacted,
            "inputs_digest": hashlib.sha256(
                canonical_json(inputs_redacted).encode("utf-8")
            ).hexdigest(),
            "prev_hash": prev_hash,
        }
        payload["hash"] = compute_hash(prev_hash, payload)

        event = AuditEvent(**payload)
        self._events.append(event)
        self._payloads.append(payload)
        self._persist(payload)
        return event

    def _persist(self, payload: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(payload) + "\n")

    # ------------------------------------------------------------- reading

    def entries(
        self,
        plan_id: str | None = None,
        disruption_id: str | None = None,
        limit: int = 200,
    ) -> list[AuditEvent]:
        events = self._events
        if plan_id:
            events = [e for e in events if e.plan_id == plan_id]
        if disruption_id:
            events = [e for e in events if e.disruption_id == disruption_id]
        return events[-limit:]

    def __len__(self) -> int:
        return len(self._events)

    # ---------------------------------------------------------- verification

    @staticmethod
    def _verify_payloads(payloads: list[dict[str, Any]]) -> ChainVerification:
        prev = GENESIS_HASH
        for index, payload in enumerate(payloads, start=1):
            expected_sequence = index
            if payload.get("sequence") != expected_sequence:
                return ChainVerification(
                    valid=False,
                    events=len(payloads),
                    broken_at=expected_sequence,
                    detail=(
                        f"sequence gap: expected {expected_sequence}, "
                        f"found {payload.get('sequence')}"
                    ),
                )
            if payload.get("prev_hash") != prev:
                return ChainVerification(
                    valid=False,
                    events=len(payloads),
                    broken_at=expected_sequence,
                    detail="prev_hash does not match the preceding event",
                )
            recomputed = compute_hash(prev, payload)
            if recomputed != payload.get("hash"):
                return ChainVerification(
                    valid=False,
                    events=len(payloads),
                    broken_at=expected_sequence,
                    detail="event content was altered after it was written",
                )
            prev = str(payload["hash"])

        return ChainVerification(
            valid=True,
            events=len(payloads),
            broken_at=None,
            detail=f"{len(payloads)} events verified from genesis.",
        )

    def verify(self) -> ChainVerification:
        """Verify the in-memory chain."""
        return self._verify_payloads(list(self._payloads))

    def verify_persisted(self) -> ChainVerification:
        """Re-read the JSONL sink and verify it.

        This is the endpoint the demo uses: hand-edit one line of
        ``audit.log.jsonl`` and the response names the sequence where the
        trail stops being trustworthy.
        """
        if self.path is None or not self.path.exists():
            return self.verify()

        payloads: list[dict[str, Any]] = []
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                payloads.append(json.loads(line))
            except json.JSONDecodeError:
                return ChainVerification(
                    valid=False,
                    events=len(payloads),
                    broken_at=line_number,
                    detail=f"line {line_number} is not valid JSON",
                )
        return self._verify_payloads(payloads)


_audit_log: AuditLog | None = None


def get_audit_log() -> AuditLog:
    global _audit_log
    if _audit_log is None:
        from .config import get_settings

        _audit_log = AuditLog(get_settings().audit_log_path)
    return _audit_log


def set_audit_log(log: AuditLog) -> None:
    """Used by tests to point the trail at a temp file."""
    global _audit_log
    _audit_log = log
