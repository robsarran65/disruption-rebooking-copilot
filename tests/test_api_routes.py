"""End-to-end HTTP: every route, the error envelope, and the approval cycle."""

from __future__ import annotations

import pytest

from conftest import BKG_DIAMOND, BKG_UMNR, DSR

# ------------------------------------------------------------------- meta


def test_health_reports_offline_in_the_test_environment(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["provider"] == "offline"
    assert body["data_counts"]["bookings"] > 0


def test_config_publishes_the_weights_that_produce_every_score(client):
    body = client.get("/api/config").json()
    assert sum(body["scoring_weights"].values()) == pytest.approx(1.0)
    assert sum(body["priority_weights"].values()) == pytest.approx(1.0)
    assert body["policy_version"]
    assert "not legal advice" in body["policy_disclaimer"].lower()
    assert "flight_facts_grounded" in body["guardrails"]


def test_graph_endpoint_returns_topology_and_mermaid(client):
    body = client.get("/api/graph").json()
    assert "load_context" in body["nodes"]
    assert body["mermaid"].startswith("flowchart TD")
    assert any(e["conditional"] for e in body["edges"])


# ------------------------------------------------------------------- data


def test_disruptions_list_and_detail(client):
    listing = client.get("/api/disruptions").json()
    assert len(listing) == 4
    assert all("passengers_affected" in d for d in listing)

    detail = client.get(f"/api/disruptions/{DSR}").json()
    assert detail["disruption"]["disruption_id"] == DSR
    assert detail["flight"]["origin"] == "ORD"


def test_impact_totals_match_the_rows(client):
    body = client.get(f"/api/disruptions/{DSR}/impact").json()
    assert body["totals"]["bookings_affected"] == len(body["affected"])
    assert body["totals"]["passengers_affected"] == sum(
        r["party_size"] for r in body["affected"]
    )
    scores = [r["priority_score"] for r in body["affected"]]
    assert scores == sorted(scores, reverse=True)


def test_flights_filter(client):
    all_flights = client.get("/api/flights").json()
    ord_lhr = client.get("/api/flights?origin=ORD&destination=LHR").json()
    assert 0 < len(ord_lhr) < len(all_flights)
    assert all(f["origin"] == "ORD" and f["destination"] == "LHR" for f in ord_lhr)


def test_booking_personal_data_is_masked_by_default(client, store):
    passenger = store.passenger(store.booking(BKG_DIAMOND).passenger_ids[0])

    masked = client.get(f"/api/bookings/{BKG_DIAMOND}").json()
    assert passenger.email not in str(masked)

    revealed = client.get(f"/api/bookings/{BKG_DIAMOND}?reveal=true").json()
    assert revealed["passengers"][0]["email"] == passenger.email


# ----------------------------------------------------------------- errors


@pytest.mark.parametrize(
    "path",
    [
        "/api/disruptions/NOPE",
        "/api/disruptions/NOPE/impact",
        "/api/bookings/NOPE",
        "/api/plans/NOPE",
    ],
)
def test_unknown_ids_return_a_404_envelope(client, path):
    response = client.get(path)
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert "NOPE" in body["error"]["message"]


def test_request_validation_returns_a_422_envelope(client):
    response = client.post(f"/api/disruptions/{DSR}/plan", json={})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


# ------------------------------------------------------------------ agent


def test_plan_returns_a_pending_plan_with_a_trace(client):
    body = client.post(
        f"/api/disruptions/{DSR}/plan", json={"booking_id": BKG_DIAMOND}
    ).json()
    assert body["status"] == "PENDING_APPROVAL"
    assert body["trace"]
    assert body["audit_event_ids"]
    assert body["recommended_option_id"]
    assert body["options"][0]["rank"] == 1
    assert body["governance"]["requires_human_approval"] is True


def test_plan_for_an_unknown_booking_is_404(client):
    response = client.post(f"/api/disruptions/{DSR}/plan", json={"booking_id": "NOPE"})
    assert response.status_code == 404


def test_weights_override_changes_the_ranking(client):
    default = client.post(
        f"/api/disruptions/{DSR}/plan", json={"booking_id": BKG_DIAMOND}
    ).json()
    tweaked = client.post(
        f"/api/disruptions/{DSR}/plan",
        json={
            "booking_id": BKG_DIAMOND,
            "weights": {"delay": 0.9, "tier": 0.02, "cost": 0.02,
                        "downline": 0.02, "compensation": 0.02, "care": 0.02},
        },
    ).json()
    assert default["recommended_option_id"] != tweaked["recommended_option_id"]


def test_incomplete_weights_override_is_rejected(client):
    response = client.post(
        f"/api/disruptions/{DSR}/plan",
        json={"booking_id": BKG_DIAMOND, "weights": {"delay": 1.0}},
    )
    assert response.status_code == 422
    assert "missing" in response.json()["error"]["message"]


def test_batch_shares_one_seat_ledger(client):
    body = client.post(f"/api/disruptions/{DSR}/plan/batch", json={"limit": 6}).json()
    summary = body["summary"]
    assert summary["planned"] == 6
    assert summary["escalated"] >= 1
    assert len(body["plans"]) == 6

    # Contention: the scarce same-day flight must not be handed out twice over.
    used: dict[tuple[str, str], int] = {}
    for plan in body["plans"]:
        option = next(
            (o for o in plan["options"] if o["option_id"] == plan["recommended_option_id"]),
            None,
        )
        if not option:
            continue
        for segment in option["segments"]:
            key = (segment["flight_id"], segment["cabin"])
            used[key] = used.get(key, 0) + option["seats_confirmed"]

    from app.models import CabinClass
    from app.store import get_store

    store = get_store()
    for (flight_id, cabin), count in used.items():
        assert count <= store.flight(flight_id).seats_for(CabinClass(cabin))


def test_plans_listing_reflects_created_plans(client):
    assert client.get("/api/plans").json() == []
    client.post(f"/api/disruptions/{DSR}/plan", json={"booking_id": BKG_DIAMOND})
    listing = client.get("/api/plans").json()
    assert len(listing) == 1
    assert listing[0]["booking_id"] == BKG_DIAMOND


# ------------------------------------------------------------- governance


def _make_plan(client, booking_id=BKG_DIAMOND):
    return client.post(
        f"/api/disruptions/{DSR}/plan", json={"booking_id": booking_id}
    ).json()


def test_full_approval_cycle(client):
    plan = _make_plan(client)
    before = len(client.get("/api/audit").json())

    response = client.post(
        f"/api/plans/{plan['plan_id']}/decision",
        json={"decision": "APPROVE", "approver_id": "ops_42",
              "approver_role": "duty_manager"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["plan"]["status"] == "APPROVED"
    assert body["decision"]["approver_id"] == "ops_42"
    assert body["decision"]["audit_event_id"]

    after = client.get("/api/audit").json()
    assert len(after) == before + 1
    assert after[-1]["actor"] == "user:ops_42"


def test_rejecting_without_a_reason_is_422(client):
    plan = _make_plan(client)
    response = client.post(
        f"/api/plans/{plan['plan_id']}/decision",
        json={"decision": "REJECT", "approver_id": "ops_42", "approver_role": "ops_agent"},
    )
    assert response.status_code == 422
    assert "reason" in response.json()["error"]["message"]


def test_rejecting_with_a_reason_succeeds(client):
    plan = _make_plan(client)
    response = client.post(
        f"/api/plans/{plan['plan_id']}/decision",
        json={"decision": "REJECT", "approver_id": "ops_42",
              "approver_role": "ops_agent", "reason": "passenger declined the routing"},
    )
    assert response.status_code == 200
    assert response.json()["plan"]["status"] == "REJECTED"


def test_deciding_twice_is_409(client):
    plan = _make_plan(client)
    payload = {"decision": "APPROVE", "approver_id": "ops_42",
               "approver_role": "duty_manager"}
    assert client.post(f"/api/plans/{plan['plan_id']}/decision", json=payload).status_code == 200
    second = client.post(f"/api/plans/{plan['plan_id']}/decision", json=payload)
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "invalid_state_transition"


def test_an_escalated_plan_can_still_be_decided(client):
    plan = _make_plan(client, BKG_UMNR)
    assert plan["status"] == "AUTO_ESCALATED"
    response = client.post(
        f"/api/plans/{plan['plan_id']}/decision",
        json={"decision": "APPROVE", "approver_id": "duty_1",
              "approver_role": "duty_manager"},
    )
    assert response.status_code == 200


def test_a_human_edit_is_re_run_through_the_guardrails(client):
    """A human override cannot bypass the compliance layer."""
    plan = _make_plan(client)
    response = client.post(
        f"/api/plans/{plan['plan_id']}/decision",
        json={
            "decision": "APPROVE",
            "approver_id": "ops_42",
            "approver_role": "duty_manager",
            "edited_message_body": "We guarantee a full refund of $5,000 today.",
        },
    )
    assert response.status_code == 409
    assert "failed compliance" in response.json()["error"]["message"]


def test_a_clean_human_edit_is_accepted(client):
    plan = _make_plan(client)
    clean = "Your flight NX0412 was cancelled. We are sorry. You are rebooked on NX0418."
    response = client.post(
        f"/api/plans/{plan['plan_id']}/decision",
        json={"decision": "APPROVE", "approver_id": "ops_42",
              "approver_role": "duty_manager", "edited_message_body": clean},
    )
    assert response.status_code == 200
    assert response.json()["plan"]["messages"][0]["body"] == clean
    assert response.json()["plan"]["messages"][0]["generated_by"] == "human:ops_42"


def test_regenerate_replaces_only_the_requested_channel(client):
    plan = _make_plan(client)
    before = {m["channel"]: m["message_id"] for m in plan["messages"]}
    body = client.post(
        f"/api/plans/{plan['plan_id']}/messages/regenerate", json={"channel": "SMS"}
    ).json()
    after = {m["channel"]: m["message_id"] for m in body["messages"]}
    assert set(before) == set(after)
    assert after["SMS"] != before["SMS"]
    assert after["EMAIL"] == before["EMAIL"]


# ------------------------------------------------------------------ audit


def test_audit_is_populated_and_verifies_after_a_full_run(client):
    client.post(f"/api/disruptions/{DSR}/plan/batch", json={"limit": 3})
    events = client.get("/api/audit").json()
    assert events
    assert [e["sequence"] for e in events] == sorted(e["sequence"] for e in events)

    verification = client.get("/api/audit/verify").json()
    assert verification["valid"] is True
    assert verification["events"] == len(events)


def test_audit_can_be_filtered_by_plan(client):
    plan = _make_plan(client)
    scoped = client.get(f"/api/audit?plan_id={plan['plan_id']}").json()
    assert scoped
    assert all(e["plan_id"] == plan["plan_id"] for e in scoped)


def test_audit_payloads_carry_no_personal_data(client, store):
    client.post(f"/api/disruptions/{DSR}/plan", json={"booking_id": BKG_DIAMOND})
    blob = str(client.get("/api/audit").json())
    passenger = store.passenger(store.booking(BKG_DIAMOND).passenger_ids[0])
    assert passenger.email not in blob
    assert passenger.phone_e164 not in blob
    assert store.booking(BKG_DIAMOND).record_locator not in blob


# ------------------------------------------------------------------- misc


def test_reset_clears_plans_but_keeps_the_audit_trail(client):
    client.post(f"/api/disruptions/{DSR}/plan", json={"booking_id": BKG_DIAMOND})
    assert client.get("/api/plans").json()
    audit_before = len(client.get("/api/audit").json())

    assert client.post("/api/reset").json()["ok"] is True
    assert client.get("/api/plans").json() == []
    assert len(client.get("/api/audit").json()) == audit_before


def test_ui_is_served_at_the_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Disruption &amp; Rebooking Copilot" in response.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_openapi_schema_is_generated(client):
    schema = client.get("/openapi.json").json()
    assert "/api/disruptions/{disruption_id}/plan" in schema["paths"]
