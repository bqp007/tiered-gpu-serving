"""The scaler: each minute it reads the settings, looks, decides, acts and logs."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import prometheus
from .copies import Bounds, Floor, bounds, least_copies, measured_floor, too_busy_to_share
from .decide import Load, Plan, decide
from .fleet import MachineError, NotSure, Observer
from .prometheus import PrometheusError
from .settings import (
    Company,
    ManagedDeployment,
    ScaledDeployment,
    SettingsError,
    load_company,
    load_deployments,
    managed,
    scaled,
)
from .traffic import Traffic

ROUND_S = 60
FLOORS_EVERY = timedelta(weeks=1)
ReadTraffic = Callable[[Company, Iterable[str], datetime, datetime], dict[str, Traffic]]


class Scaler:
    def __init__(self, config: Path, observer: Observer, read_traffic: ReadTraffic = prometheus.traffic):
        self._config, self._observer, self._read_traffic = config, observer, read_traffic
        self._floors: dict[str, Floor] = {}
        self._floors_at = datetime.min.replace(tzinfo=UTC)
        self._floors_for: dict[str, ScaledDeployment] = {}  # the records they were measured for
        self._last_entry: dict | None = None

    def round(self, now: datetime) -> dict | None:
        """One minute. Returns what to log; None when nothing changed."""
        try:
            company = load_company(self._config / "company.yaml")
            records = load_deployments(self._config / "deployments.yaml", company)
            if company.scaler.mode == "pause":
                return self._new({"mode": "pause"})
            if not managed(records):
                return self._new({"no action": "no record has `copies`"})
            fleet = self._observer.fleet(company, records, now)
        except (SettingsError, NotSure) as error:
            return self._new({"no action": str(error)})
        entry: dict = {"mode": company.scaler.mode}
        try:
            self._measure_floors(company, scaled(records), now)
        except PrometheusError as error:  # the floors measured before stay
            entry["metrics"] = str(error)
        deployments = managed(records)
        recent: dict[str, Traffic] = {}
        try:
            recent = self._recent(company, deployments, now)
        except PrometheusError as error:  # no copy is removed, and failed ones are replaced
            entry["metrics"] = str(error)
        loads = {name: Load.of(traffic.demands(deployments[name].capacity)) for name, traffic in recent.items()}
        limits = {name: self._bounds(company, d, recent.get(name)) for name, d in deployments.items()}
        plan = decide(company, deployments, limits, loads, fleet)
        if company.scaler.mode == "act":
            entry["actions"] = self._act(company, plan)
        else:
            entry["actions"] = [_describe(action) for action in plan.first(company.scaler.actions_per_minute)]
        if plan.no_room:
            entry["no room"] = dict(plan.no_room)
        return entry if plan.no_room else self._new(entry)  # every minute without room is counted

    def _new(self, entry: dict) -> dict | None:
        if entry == self._last_entry:
            return None
        self._last_entry = entry
        return entry

    def _measure_floors(self, company: Company, deployments: dict[str, ScaledDeployment], now: datetime) -> None:
        if deployments != self._floors_for or now - self._floors_at >= FLOORS_EVERY:
            past = self._read_traffic(company, deployments, now - timedelta(company.placement.history_days), now)
            load = company.scaler.add_at_load
            self._floors = {name: measured_floor(d, past[name], load) for name, d in deployments.items()}
            self._floors_for, self._floors_at = deployments, now

    def _bounds(self, company: Company, d: ManagedDeployment, recent: Traffic | None) -> Bounds:
        # The last measured floor, or the least when none was measured for this record.
        floor = self._floors[d.name].copies if self._floors_for.get(d.name) == d else least_copies(d)
        known = recent is not None and recent.known_minutes > 0
        return bounds(d, floor, too_busy_to_share(company, recent) if known else None)

    def _recent(self, company: Company, deployments: dict[str, ManagedDeployment], now: datetime) -> dict[str, Traffic]:
        end = now.replace(second=0, microsecond=0)
        start = end - timedelta(minutes=company.scaler.remove_after_minutes)
        return self._read_traffic(company, deployments, start, end)

    def _act(self, company: Company, plan: Plan) -> list[dict]:
        results = []
        for action in plan.first(company.scaler.actions_per_minute):
            result = _describe(action)
            try:
                if log := self._observer.act(company, action):
                    result["log"] = log
            except MachineError as error:  # the next minute sees the real state and tries again
                result["error"] = str(error)
            results.append(result)
        return results


def _describe(action) -> dict:
    return {"do": type(action).__name__.lower(), **dataclasses.asdict(action)}


def main(config: Path) -> int:
    scaler = Scaler(config, Observer())
    while True:
        started = time.monotonic()
        now = datetime.now(UTC)
        entry = scaler.round(now)
        if entry is not None:
            print(json.dumps({"time": now.isoformat(timespec="seconds"), **entry}), flush=True)
        time.sleep(max(0.0, ROUND_S - (time.monotonic() - started)))
