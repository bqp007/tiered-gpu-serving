"""The scaler's minute: read the settings, look, decide, act, log."""

from __future__ import annotations

import dataclasses
import fcntl
import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .. import prometheus, rules
from ..prometheus import PrometheusError
from ..settings import Company, ScaledDeployment, SettingsError, load_company, load_deployments, scaled
from .decide import Load, Plan, decide
from .observe import MachineError, NotSure, Observer

ROUND_S = 60
FLOORS_EVERY = timedelta(weeks=1)
ReadTraffic = Callable[[Company, Iterable[str], datetime, datetime], dict[str, rules.Traffic]]


class Scaler:
    def __init__(self, config: Path, observer: Observer, read_traffic: ReadTraffic = prometheus.traffic):
        self._config, self._observer, self._read_traffic = config, observer, read_traffic
        self._floors: dict[str, rules.Floor] = {}
        self._floors_at = datetime.min.replace(tzinfo=UTC)
        self._floors_for: dict[str, ScaledDeployment] = {}  # the records they were measured for
        self._last_entry: dict | None = None

    def round(self, now: datetime) -> dict | None:
        """One minute. Returns what to log; None when nothing changed."""
        try:
            company = load_company(self._config / "company.yaml")
            deployments = scaled(load_deployments(self._config / "deployments.yaml", company))
            if company.scaler.mode == "pause":
                return self._new({"mode": "pause"})
            fleet = self._observer.fleet(company, now)
        except (SettingsError, NotSure) as error:
            return self._new({"no action": str(error)})
        entry: dict = {"mode": company.scaler.mode}
        try:
            self._measure_floors(company, deployments, now)
        except PrometheusError as error:  # the floors measured before stay
            entry["metrics"] = str(error)
        loads: dict[str, Load] = {}
        try:
            loads = self._loads(company, deployments, now)
        except PrometheusError as error:  # no copy is removed, and failed ones are replaced up to the floors
            entry["metrics"] = str(error)
        floors = {name: rules.floor_at(self._floor(d), d, now) for name, d in deployments.items()}
        plan = decide(company, deployments, floors, loads, fleet)
        if company.scaler.mode == "act":
            entry["actions"] = self._act(company, plan)
        else:
            entry["actions"] = [_describe(action) for action in plan.actions]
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
            self._floors = {n: rules.measured_floor(d, past[n], load) for n, d in deployments.items()}
            self._floors_for, self._floors_at = deployments, now

    def _floor(self, d: ScaledDeployment) -> int:
        """The last measured one, or the least when none was measured for this record."""
        return self._floors[d.name].copies if self._floors_for.get(d.name) == d else rules.least_copies(d)

    def _loads(self, company: Company, deployments: dict[str, ScaledDeployment], now: datetime) -> dict[str, Load]:
        end = now.replace(second=0, microsecond=0)
        start = end - timedelta(minutes=company.scaler.remove_after_minutes)
        past = self._read_traffic(company, deployments, start, end)
        return {name: Load.of(past[name].demands(d.capacity)) for name, d in deployments.items()}

    def _act(self, company: Company, plan: Plan) -> list[dict]:
        results = []
        for action in plan.actions:
            result = _describe(action)
            try:
                self._observer.act(company, action)
            except MachineError as error:  # the next minute sees the real state and tries again
                result["error"] = str(error)
            results.append(result)
        return results


def _describe(action) -> dict:
    return {"do": type(action).__name__.lower(), **dataclasses.asdict(action)}


def main(config: Path) -> int:
    state = Path(load_company(config / "company.yaml").scaler.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    with open(state / "scaler.lock", "w") as lock, open(state / "actions.jsonl", "a", buffering=1) as log:
        fcntl.flock(lock, fcntl.LOCK_EX)  # a second scaler waits here
        scaler = Scaler(config, Observer())
        while True:
            started = time.monotonic()
            now = datetime.now(UTC)
            entry = scaler.round(now)
            if entry is not None:
                line = json.dumps({"time": now.isoformat(timespec="seconds"), **entry})
                print(line, flush=True)
                log.write(line + "\n")
            time.sleep(max(0.0, ROUND_S - (time.monotonic() - started)))
