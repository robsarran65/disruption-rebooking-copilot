"""In-memory repository over the seed JSON, plus the seat-inventory ledger.

A real deployment would put a PSS / inventory service behind this interface.
Everything downstream depends only on the methods here, so swapping the
backing store is a single-file change.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .config import Settings, get_settings
from .models import (
    Airport,
    Booking,
    CabinClass,
    Disruption,
    Flight,
    Passenger,
    RecoveryPlan,
)


class NotFound(KeyError):
    """Raised when an id does not resolve. Mapped to HTTP 404 in routes."""

    def __str__(self) -> str:
        # KeyError.__str__ wraps the message in repr quotes, which leaks into
        # API error bodies as "'unknown booking_id: X'".
        return str(self.args[0]) if self.args else self.__class__.__name__


class Store:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._policy: dict = {}
        self.airports: dict[str, Airport] = {}
        self.flights: dict[str, Flight] = {}
        self.passengers: dict[str, Passenger] = {}
        self.bookings: dict[str, Booking] = {}
        self.disruptions: dict[str, Disruption] = {}
        self.plans: dict[str, RecoveryPlan] = {}
        self._bookings_by_flight: dict[str, list[str]] = defaultdict(list)
        self.load()

    # ---------------------------------------------------------------- load

    def _read(self, name: str) -> object:
        path: Path = self.settings.data_dir / name
        return json.loads(path.read_text(encoding="utf-8"))

    def load(self) -> None:
        """(Re)load seed data from disk and discard any runtime state."""
        self._policy = self._read("policy.json")  # type: ignore[assignment]
        self.airports = {a["code"]: Airport(**a) for a in self._read("airports.json")}
        self.flights = {f["flight_id"]: Flight(**f) for f in self._read("flights.json")}
        self.passengers = {p["passenger_id"]: Passenger(**p) for p in self._read("passengers.json")}
        self.bookings = {b["booking_id"]: Booking(**b) for b in self._read("bookings.json")}
        self.disruptions = {
            d["disruption_id"]: Disruption(**d) for d in self._read("disruptions.json")
        }

        self._bookings_by_flight = defaultdict(list)
        for booking in self.bookings.values():
            for segment in booking.segments:
                self._bookings_by_flight[segment.flight_id].append(booking.booking_id)

        self.plans = {}

    # ------------------------------------------------------------ policy

    @property
    def policy(self) -> dict:
        return self._policy

    @property
    def policy_version(self) -> str:
        return str(self._policy.get("policy_version", "unknown"))

    def min_connect_time(self, station: str) -> int:
        mct = self._policy["min_connect_times"]
        return int(mct.get(station, mct["DEFAULT"]))

    def great_circle_km(self, origin: str, destination: str) -> int:
        """Haversine distance between two stations.

        EU261 compensation bands are set by the great circle from origin to
        *final destination*, not by the sum of the legs flown - a two-stop
        reroute must not push a booking into a higher compensation band.
        """
        try:
            a, b = self.airports[origin], self.airports[destination]
        except KeyError as exc:
            raise NotFound(f"unknown airport code: {exc.args[0]}") from exc

        p1, p2 = math.radians(a.lat), math.radians(b.lat)
        dp = math.radians(b.lat - a.lat)
        dl = math.radians(b.lon - a.lon)
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return round(2 * 6371 * math.asin(math.sqrt(h)))

    # ------------------------------------------------------------ lookups

    def flight(self, flight_id: str) -> Flight:
        try:
            return self.flights[flight_id]
        except KeyError as exc:
            raise NotFound(f"unknown flight_id: {flight_id}") from exc

    def booking(self, booking_id: str) -> Booking:
        try:
            return self.bookings[booking_id]
        except KeyError as exc:
            raise NotFound(f"unknown booking_id: {booking_id}") from exc

    def passenger(self, passenger_id: str) -> Passenger:
        try:
            return self.passengers[passenger_id]
        except KeyError as exc:
            raise NotFound(f"unknown passenger_id: {passenger_id}") from exc

    def disruption(self, disruption_id: str) -> Disruption:
        try:
            return self.disruptions[disruption_id]
        except KeyError as exc:
            raise NotFound(f"unknown disruption_id: {disruption_id}") from exc

    def plan(self, plan_id: str) -> RecoveryPlan:
        try:
            return self.plans[plan_id]
        except KeyError as exc:
            raise NotFound(f"unknown plan_id: {plan_id}") from exc

    def passengers_for(self, booking: Booking) -> list[Passenger]:
        return [self.passenger(pid) for pid in booking.passenger_ids]

    def bookings_on_flight(self, flight_id: str) -> list[Booking]:
        return [self.booking(bid) for bid in self._bookings_by_flight.get(flight_id, [])]

    def bookings_for_disruption(self, disruption: Disruption) -> list[Booking]:
        return self.bookings_on_flight(disruption.flight_id)

    # ------------------------------------------------------------ search

    def search_flights(
        self,
        origin: str | None = None,
        destination: str | None = None,
        after: str | None = None,
        carrier: str | None = None,
    ) -> list[Flight]:
        results = list(self.flights.values())
        if origin:
            results = [f for f in results if f.origin == origin.upper()]
        if destination:
            results = [f for f in results if f.destination == destination.upper()]
        if carrier:
            results = [f for f in results if f.carrier == carrier.upper()]
        if after:
            from datetime import datetime

            cutoff = datetime.fromisoformat(after)
            results = [f for f in results if f.scheduled_departure >= cutoff]
        return sorted(results, key=lambda f: f.scheduled_departure)

    # ---------------------------------------------------- inventory ledger

    def inventory_snapshot(self) -> dict[str, dict[CabinClass, int]]:
        """A mutable copy of live seat counts.

        The contention pass works against this copy so a planning run never
        mutates real inventory - reserving seats is a separate, explicit step
        that would happen only after human approval.
        """
        return {fid: deepcopy(f.seats_available) for fid, f in self.flights.items()}

    # -------------------------------------------------------------- plans

    def save_plan(self, plan: RecoveryPlan) -> RecoveryPlan:
        self.plans[plan.plan_id] = plan
        return plan

    def list_plans(
        self, disruption_id: str | None = None, status: str | None = None
    ) -> list[RecoveryPlan]:
        plans = list(self.plans.values())
        if disruption_id:
            plans = [p for p in plans if p.disruption_id == disruption_id]
        if status:
            plans = [p for p in plans if p.status.value == status]
        return sorted(plans, key=lambda p: p.created_at, reverse=True)

    # --------------------------------------------------------------- misc

    def counts(self) -> dict[str, int]:
        return {
            "airports": len(self.airports),
            "flights": len(self.flights),
            "passengers": len(self.passengers),
            "bookings": len(self.bookings),
            "disruptions": len(self.disruptions),
            "plans": len(self.plans),
        }


_store: Store | None = None


def get_store() -> Store:
    global _store
    if _store is None:
        _store = Store()
    return _store


def reset_store() -> Store:
    """Reload seed data and clear plans. Backs ``POST /api/reset``."""
    store = get_store()
    store.load()
    return store
