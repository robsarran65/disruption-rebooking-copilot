"""The explainable multi-objective scoring function.

Pure functions, no I/O, no LLM. This module is the load-bearing claim of the
whole project: the money decision is auditable arithmetic that sums to a
number you can decompose on screen, and the model only writes prose about it.

The central invariant, asserted in the test suite:

    sum(weighted_contributions.values()) * 100 == score

Every factor is normalised to [0, 1] as *goodness* - higher is always better -
so contributions are directly comparable in a stacked bar chart.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import SCORING_CAPS, SCORING_WEIGHTS

FACTOR_LABELS: dict[str, str] = {
    "delay": "Delay",
    "tier": "Tier fit",
    "cost": "Cost",
    "downline": "Downline",
    "compensation": "Compensation",
    "care": "Care",
}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


# --------------------------------------------------------------------------
# Individual factors
# --------------------------------------------------------------------------


def factor_delay(delay_minutes: float, cap: float | None = None) -> float:
    """Time-to-destination. Linear with a 24h cap.

    Linear-with-cap is chosen over an exponential curve on purpose: it keeps
    the contribution explainable as ``weight x factor``. The honest cost is
    that it under-penalises a catastrophic 20-hour delay relative to how an
    ops controller actually feels about one.
    """
    cap = cap or SCORING_CAPS["DELAY_CAP_MIN"]
    return clamp(1.0 - max(0.0, delay_minutes) / cap)


def tier_shortfall(
    *,
    cabin_delta: int,
    same_carrier: bool,
    added_connections: int,
) -> float:
    """How far this option falls short of the service level that was bought.

    0.0 = no shortfall. 1.0 = the worst modelled combination.
    """
    downgrade_levels = min(abs(min(cabin_delta, 0)), 3)
    return clamp(
        0.60 * (downgrade_levels / 3)
        + 0.25 * (0.0 if same_carrier else 1.0)
        + 0.15 * (min(max(added_connections, 0), 2) / 2)
    )


def factor_tier(
    *,
    tier_weight: float,
    cabin_delta: int,
    same_carrier: bool,
    added_connections: int,
) -> float:
    """Loyalty-weighted service-level preservation.

    A shortfall costs a Diamond passenger the full amount and a no-status
    passenger nothing, which is what makes tier discriminate between options
    rather than just between people.
    """
    shortfall = tier_shortfall(
        cabin_delta=cabin_delta,
        same_carrier=same_carrier,
        added_connections=added_connections,
    )
    return clamp(1.0 - tier_weight * shortfall)


def factor_cost(cost_usd: float, cap: float | None = None) -> float:
    cap = cap or SCORING_CAPS["COST_CAP_USD"]
    return clamp(1.0 - max(0.0, cost_usd) / cap)


def factor_downline(impact_count: float, cap: float | None = None) -> float:
    cap = cap or SCORING_CAPS["DOWNLINE_CAP"]
    return clamp(1.0 - max(0.0, impact_count) / cap)


def factor_compensation(exposure_usd: float, cap: float | None = None) -> float:
    """Regulatory exposure created by *this option's* arrival delay.

    Recomputed per option rather than per booking, which is what puts it in
    genuine tension with ``delay``: a cheaper, later flight can cross an
    EU261 threshold and cost more than the fare saved.
    """
    cap = cap or SCORING_CAPS["COMP_CAP_USD"]
    return clamp(1.0 - max(0.0, exposure_usd) / cap)


@dataclass(frozen=True)
class CarePenalty:
    reason: str
    amount: float


def factor_care(penalties: list[CarePenalty]) -> float:
    """Special-needs and party-integrity suitability. Starts at 1.0."""
    return clamp(1.0 - sum(p.amount for p in penalties))


# --------------------------------------------------------------------------
# Composite
# --------------------------------------------------------------------------


def composite(
    factors: dict[str, float],
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Weighted sum -> (score out of 100, per-factor contributions).

    Contributions are stored un-scaled (weight x factor) so the invariant
    ``sum(contributions) * 100 == score`` holds exactly.
    """
    weights = weights or SCORING_WEIGHTS
    missing = set(weights) - set(factors)
    if missing:
        raise ValueError(f"missing factors for scoring: {sorted(missing)}")

    contributions = {key: round(weights[key] * factors[key], 6) for key in weights}
    score = round(sum(contributions.values()) * 100, 1)
    return score, contributions


def confidence(
    *,
    top_score: float,
    second_score: float | None,
    feasible_count: int,
    considered_count: int,
    margin_points: float | None = None,
) -> float:
    """How much the recommendation should be trusted, 0-1.

    Two independent signals: how clearly the top option beats the runner-up,
    and how much of the search space survived the feasibility gates. A single
    viable option gets a deliberately mediocre margin - one choice is not the
    same as a confident choice.
    """
    margin_points = margin_points or 25.0

    if second_score is None:
        margin = 0.40
    else:
        margin = clamp((top_score - second_score) / margin_points)

    feasibility_ratio = feasible_count / max(considered_count, 1)
    return round(clamp(0.50 + 0.30 * margin + 0.20 * feasibility_ratio, 0.0, 0.99), 3)


# --------------------------------------------------------------------------
# Human-readable rationale
# --------------------------------------------------------------------------


def rationale_lines(
    *,
    factors: dict[str, float],
    contributions: dict[str, float],
    weights: dict[str, float] | None = None,
    notes: dict[str, str] | None = None,
) -> list[str]:
    """One line per factor: what it measured, and what it was worth.

    Rendered next to the stacked contribution bar in the UI, so every point
    on screen traces back to a named formula.
    """
    weights = weights or SCORING_WEIGHTS
    notes = notes or {}
    lines: list[str] = []
    for key in weights:
        label = FACTOR_LABELS.get(key, key.title())
        note = notes.get(key, "")
        detail = f"{note} " if note else ""
        lines.append(
            f"{label}: {detail}(factor {factors[key]:.2f} x weight "
            f"{weights[key]:.2f} = {contributions[key] * 100:.1f} pts)"
        )
    return lines


def top_drivers(contributions: dict[str, float], weights: dict[str, float] | None = None) -> str:
    """A one-sentence summary naming the best and worst contributors.

    Ranked by *shortfall against the maximum this factor could have earned*,
    not by raw contribution - otherwise a high-weight factor always looks
    like the best driver regardless of how it actually scored.
    """
    weights = weights or SCORING_WEIGHTS
    if not contributions:
        return ""

    shortfalls = {key: weights[key] - value for key, value in contributions.items()}
    best = sorted(shortfalls, key=lambda k: shortfalls[k])[:2]
    worst = max(shortfalls, key=lambda k: shortfalls[k])

    strengths = " and ".join(FACTOR_LABELS.get(k, k).lower() for k in best)
    weakness = FACTOR_LABELS.get(worst, worst).lower()

    if shortfalls[worst] < 0.01:
        return f"Strong on {strengths}, with no material weakness."
    return f"Strong on {strengths}; weakest on {weakness}."
