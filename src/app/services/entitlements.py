"""EU261 / UK261 / US DOT entitlement rules.

Every rule reads its numbers from ``src/data/policy.json`` rather than
hardcoding them, so the regulatory layer is versioned configuration that a
compliance reviewer can read without opening Python.

This is an illustrative simplification, not legal advice - see the
``disclaimer`` field in policy.json. Real EU261 has connecting-flight nuance,
final-destination rules, and extensive extraordinary-circumstances case law
that is out of scope here.
"""

from __future__ import annotations

import math

from ..models import Booking, DisruptionCause, Entitlements

#: Causes the regulations treat as extraordinary circumstances, which
#: extinguish the cash-compensation obligation while leaving duty of care.
EXTRAORDINARY_CAUSES = {
    DisruptionCause.WEATHER,
    DisruptionCause.ATC,
    DisruptionCause.SECURITY,
    DisruptionCause.BIRD_STRIKE,
}


def distance_band(policy: dict, great_circle_km: int) -> str:
    bands = policy["eu261"]["distance_bands"]
    for name in ("SHORT", "MEDIUM"):
        max_km = bands[name]["max_km"]
        if max_km is not None and great_circle_km <= max_km:
            return name
    return "LONG"


def compute_entitlements(
    *,
    policy: dict,
    booking: Booking,
    great_circle_km: int,
    delay_minutes: int,
    is_carrier_controllable: bool,
    overnight_required: bool,
) -> Entitlements:
    """Resolve cash compensation, duty of care, and rebooking rights.

    ``delay_minutes`` is the arrival delay at the passenger's *final*
    destination under the option being evaluated - not the departure delay.
    """
    version = policy["policy_version"]
    reasoning: list[str] = []
    care: list[str] = []
    cash = 0.0
    refund_eligible = False
    regime: str = "NONE"
    band = "NA"

    eu = policy["eu261"]
    dot = policy["dot"]

    # ---------------------------------------------------------- duty of care
    doc = policy["duty_of_care"]
    if delay_minutes >= doc["meal_voucher_delay_minutes"]:
        care.append("meal_voucher")
        reasoning.append(
            f"Duty of care: arrival delay {delay_minutes} min "
            f">= {doc['meal_voucher_delay_minutes']} min -> meal voucher."
        )
    if overnight_required:
        care.extend(["hotel_night", "ground_transport"])
        reasoning.append(
            "Duty of care: reaccommodation crosses to a later calendar day "
            "-> hotel night and ground transport."
        )
    if delay_minutes >= doc["meal_voucher_delay_minutes"]:
        care.append("comms")

    # ------------------------------------------------------------- EU261/UK261
    if booking.jurisdiction in eu["jurisdictions"]:
        regime = "EU261"
        band = distance_band(policy, great_circle_km)
        refund_eligible = delay_minutes >= 300  # Art.6(1)(iii) re-routing/refund right

        if not is_carrier_controllable:
            reasoning.append(
                "EU261 Art.5(3): extraordinary circumstances - no cash "
                "compensation due. Duty of care still applies."
            )
        elif delay_minutes < eu["min_delay_minutes"]:
            reasoning.append(
                f"EU261 Art.7: arrival delay {delay_minutes} min is below the "
                f"{eu['min_delay_minutes']} min threshold - no cash compensation."
            )
        else:
            amount_eur = float(eu["distance_bands"][band]["amount_eur"])
            citation = f"EU261 Art.7(1): {band} band ({great_circle_km} km) -> EUR{amount_eur:.0f}"

            reduction = eu["long_haul_reduction"]
            if band == reduction["applies_band"] and delay_minutes < reduction["delay_lt_minutes"]:
                amount_eur *= reduction["multiplier"]
                citation += (
                    f"; {reduction['citation']}: delay < "
                    f"{reduction['delay_lt_minutes']} min -> reduced by "
                    f"{int((1 - reduction['multiplier']) * 100)}%"
                )

            cash = round(amount_eur * eu["eur_usd_rate"] * booking.party_size, 2)
            reasoning.append(citation)
            reasoning.append(
                f"Per-passenger EUR{amount_eur:.0f} x {booking.party_size} pax "
                f"@ {eu['eur_usd_rate']} USD/EUR = ${cash:,.2f}."
            )

    # ------------------------------------------------------------------- DOT
    elif booking.jurisdiction in dot["jurisdictions"]:
        regime = "DOT"
        international = booking.origin[:1] != booking.final_destination[:1] or (
            great_circle_km > 3000
        )
        threshold = (
            dot["refund_delay_minutes_international"]
            if international
            else dot["refund_delay_minutes_domestic"]
        )
        reasoning.append(
            f"{dot['citation']}: no statutory cash compensation in the US; "
            f"the obligation is a refund on significant delay "
            f"({threshold} min for this itinerary)."
        )
        if delay_minutes >= threshold:
            refund_eligible = True
            probability = dot["refund_request_probability"]
            cash = round(booking.fare_paid_usd * probability, 2)
            reasoning.append(
                f"Refund becomes available: modelling exposure as "
                f"${booking.fare_paid_usd:,.2f} fare x {probability:.0%} "
                f"take-up = ${cash:,.2f}."
            )
    else:
        reasoning.append(
            f"Jurisdiction {booking.jurisdiction} is outside the modelled "
            "EU261 and DOT regimes - duty of care only."
        )

    # -------------------------------------------------------- rebooking right
    if regime == "EU261":
        rebooking_right = "next_available_any_carrier"
    elif refund_eligible:
        rebooking_right = "next_available_own_metal_or_refund"
    else:
        rebooking_right = "next_available_own_metal"

    return Entitlements(
        regime=regime,  # type: ignore[arg-type]
        distance_band=band,  # type: ignore[arg-type]
        cash_compensation_usd=cash,
        duty_of_care=care,
        rebooking_right=rebooking_right,
        refund_eligible=refund_eligible,
        reasoning=reasoning,
        policy_version=version,
    )


def care_cost_usd(policy: dict, entitlements: Entitlements, party_size: int) -> float:
    """Dollar cost of the duty-of-care items owed to this booking."""
    doc = policy["duty_of_care"]
    total = 0.0
    if "meal_voucher" in entitlements.duty_of_care:
        total += doc["meal_voucher_usd_per_pax"] * party_size
    if "hotel_night" in entitlements.duty_of_care:
        rooms = math.ceil(party_size / doc["pax_per_room"])
        total += doc["hotel_usd_per_room"] * rooms
    if "ground_transport" in entitlements.duty_of_care:
        total += doc["ground_transport_usd"]
    return round(total, 2)
