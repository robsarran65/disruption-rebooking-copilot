"""Settings, scoring weights, and thresholds.

Everything tunable lives here rather than being scattered through the
services, and the whole object is published at ``GET /api/config`` so the UI
can render the weights that produced a score. Nothing about the decision
logic is hidden from the person reviewing it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

try:  # optional dependency; the app runs fine without it
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - exercised only when dotenv is absent
    pass

PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = SRC_ROOT.parent

# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

#: Multi-objective weights for ``option_score``. Every factor is normalised to
#: [0, 1] as *goodness* (higher is better) so the weighted contributions are
#: directly comparable in the UI bar chart. Must sum to 1.0.
SCORING_WEIGHTS: dict[str, float] = {
    "delay": 0.30,  # passenger time-to-destination
    "tier": 0.15,  # loyalty / service-level entitlement preservation
    "cost": 0.15,  # airline reaccommodation cost
    "downline": 0.15,  # network and seat-contention impact
    "compensation": 0.15,  # regulatory compensation exposure
    "care": 0.10,  # special-needs and party-integrity suitability
}

assert abs(sum(SCORING_WEIGHTS.values()) - 1.0) < 1e-9, "scoring weights must sum to 1.0"

#: Normalisation caps. Linear-with-cap is chosen over an exponential curve
#: deliberately: it keeps every contribution explainable as
#: ``weight x factor``. The tradeoff is that it under-penalises catastrophic
#: 20-hour delays relative to how an ops controller actually feels about them.
SCORING_CAPS: dict[str, float] = {
    "DELAY_CAP_MIN": 1440.0,  # 24h
    "COST_CAP_USD": 1500.0,
    "DOWNLINE_CAP": 20.0,
    "COMP_CAP_USD": 700.0,
}

#: Loyalty weighting used by the ``tier`` factor. Higher tier means a cabin
#: downgrade or an off-metal reroute costs the option more.
TIER_WEIGHT: dict[str, float] = {
    "NONE": 0.00,
    "SILVER": 0.25,
    "GOLD": 0.50,
    "PLATINUM": 0.75,
    "DIAMOND": 1.00,
}

#: Used by ``priority_score`` to order *passengers* competing for scarce seats.
FARE_BRAND_VALUE: dict[str, float] = {
    "BASIC": 0.10,
    "RESTRICTED": 0.35,
    "SEMI_FLEX": 0.70,
    "FLEX": 1.00,
}

#: Weights for ``priority_score``, which orders *passengers* competing for
#: scarce seats (distinct from ``option_score``, which orders options within
#: one booking). Duty-of-care urgency is weighted above commercial loyalty on
#: purpose: an unaccompanied minor outranks a Diamond flyer for the last seat.
#: Must sum to 1.0.
PRIORITY_WEIGHTS: dict[str, float] = {
    "special_needs_urgency": 0.35,
    "loyalty_tier": 0.22,
    "fare_brand": 0.13,
    "onward_connection": 0.15,
    "time_disrupted": 0.15,
}

assert abs(sum(PRIORITY_WEIGHTS.values()) - 1.0) < 1e-9, "priority weights must sum to 1.0"

#: How urgently a special need needs to be handled, 0-1.
SPECIAL_NEED_URGENCY: dict[str, float] = {
    "UMNR": 1.00,
    "WCHC": 0.90,
    "MEDICAL": 0.85,
    "WCHR": 0.60,
    "INFANT_IN_ARMS": 0.55,
    "BLIND": 0.50,
    "DEAF": 0.45,
    "SERVICE_ANIMAL": 0.40,
}

# --------------------------------------------------------------------------
# Governance thresholds
# --------------------------------------------------------------------------

THRESHOLDS: dict[str, float] = {
    #: Below this, ``rank_options`` routes straight to human escalation.
    "CONFIDENCE_MIN": 0.55,
    #: A score gap this wide counts as full decision margin.
    "CONFIDENCE_MARGIN_POINTS": 25.0,
    #: Cash compensation at or above this escalates to a duty manager.
    "ESCALATE_COMPENSATION_USD": 500.0,
    #: Reaccommodation cost at or above this escalates.
    "ESCALATE_COST_USD": 1000.0,
    #: Parties at or above this size escalate (rebooking them is disruptive).
    "ESCALATE_PARTY_SIZE": 5,
    #: Risk level MEDIUM kicks in at this cost.
    "RISK_MEDIUM_COST_USD": 400.0,
}

#: Hard ceiling on graph steps. A cycle-guard, not a tuning knob.
MAX_GRAPH_STEPS = 20


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, resolved once at import time."""

    data_dir: Path = SRC_ROOT / "data"
    ui_dir: Path = SRC_ROOT / "ui"
    audit_log_path: Path = field(
        default_factory=lambda: Path(os.environ.get("COPILOT_AUDIT_LOG", "audit.log.jsonl"))
    )

    anthropic_model: str = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5")
    force_offline: bool = os.environ.get("COPILOT_FORCE_OFFLINE", "0") == "1"

    weights: dict[str, float] = field(default_factory=lambda: dict(SCORING_WEIGHTS))
    caps: dict[str, float] = field(default_factory=lambda: dict(SCORING_CAPS))
    thresholds: dict[str, float] = field(default_factory=lambda: dict(THRESHOLDS))

    @property
    def has_anthropic_credentials(self) -> bool:
        """True when a live provider *could* be constructed.

        Deliberately does no network call: the promise is that a clone runs in
        under a minute, and a startup round-trip would break that.
        """
        if self.force_offline:
            return False
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Drop the memoised Settings. Used by tests that patch the environment."""
    get_settings.cache_clear()
