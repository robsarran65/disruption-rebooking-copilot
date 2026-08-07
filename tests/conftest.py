"""Shared fixtures.

Every test runs against the deterministic provider, so the suite needs no
API key and no network. ``COPILOT_FORCE_OFFLINE`` is set before the app is
imported so the setting is baked into the cached ``Settings``.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

os.environ["COPILOT_FORCE_OFFLINE"] = "1"

import pytest  # noqa: E402

from app.audit import AuditLog, set_audit_log  # noqa: E402
from app.config import get_settings, reset_settings_cache  # noqa: E402
from app.llm import OfflineProvider  # noqa: E402
from app.store import Store, get_store  # noqa: E402

#: The seed scenarios are authored around a fixed moment, matching
#: ``routes.DEMO_CLOCK``, so scoring is reproducible.
FROZEN_NOW = datetime(2026, 8, 8, 19, 30, tzinfo=UTC)

DSR = "DSR-001"
BKG_DIAMOND = "BKG-0001"
BKG_UMNR = "BKG-0002"
BKG_FAMILY = "BKG-0003"
BKG_WCHC = "BKG-0004"
BKG_COUPLE = "BKG-0005"
BKG_BASIC = "BKG-0006"


@pytest.fixture(autouse=True)
def _isolate_audit(tmp_path, monkeypatch):
    """Point the audit trail at a temp file and reset it between tests."""
    monkeypatch.setenv("COPILOT_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    reset_settings_cache()
    log = AuditLog(tmp_path / "audit.jsonl")
    set_audit_log(log)
    yield log
    reset_settings_cache()


@pytest.fixture
def audit(_isolate_audit) -> AuditLog:
    return _isolate_audit


@pytest.fixture
def settings():
    return get_settings()


@pytest.fixture
def store() -> Store:
    s = get_store()
    s.load()  # reset any plans a previous test created
    return s


@pytest.fixture
def provider() -> OfflineProvider:
    return OfflineProvider()


@pytest.fixture
def now() -> datetime:
    return FROZEN_NOW


@pytest.fixture
def client(store):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
