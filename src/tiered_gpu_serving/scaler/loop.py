"""The scaler's minute: read the settings, look, decide, act, log."""

from __future__ import annotations

import dataclasses
import fcntl
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .. import rules
from ..prometheus import PrometheusError
from ..settings import Company, Deployment, SettingsError, load_company, load_deployments
from . import history
from .decide import Load, Plan, decide
from .observe import MachineError, NotSure, Observer

ROUND_S = 60
FLOORS_EVERY = timedelta(weeks=1)


class Scaler:
    def __init__(self, config: Path, observer: Observer):
        self._config, self._observer = config, observer
        self._floors: dict[str, rules.Floor] = {}
        self._floors_at: datetime | None = None
        self._last_entry: dict | None = None

    def round(self, now: datetime) -> dict | None:
        """One minute. Returns what to log; None when nothing changed."""
        try:
            company = load_company(self._config / "company.yaml")
            deployments = load_deployments(self._config / "deployments.yaml", company)
            if company.scaler.mode == "pause":
                return self._new({"mode": "pause"})
            floors = self._current_floors(company, deployments, now)
            fleet = self._observer.fleet(company, now)
        except (SettingsError, PrometheusError, NotSure) as error:
            return self._new({"no action": str(error)})
        entry: dict = {"mode": company.scaler.mode}
        try:
            loads = self._loads(company, deployments, now)
        except PrometheusError as error:
            loads, entry["metrics"] = {}, str(error)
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

    def _current_floors(self, company: Company, deployments: dict[str, Deployment], now: datetime) -> dict[str, int]:
        names = set(company.scaler.deployments)
        if self._floors_at is None or now - self._floors_at >= FLOORS_EVERY or names != set(self._floors):
            self._floors = history.measured_floors(company, deployments, now)
            self._floors_at = now
        return {name: rules.floor_at(floor.copies, deployments[name], now) for name, floor in self._floors.items()}

    def _loads(self, company: Company, deployments: dict[str, Deployment], now: datetime) -> dict[str, Load]:
        end = now.replace(second=0, microsecond=0)
        past = history.traffic(company, end - timedelta(minutes=company.scaler.remove_after_minutes), end)
        return {name: history.load(history.demands(deployments[name], traffic)) for name, traffic in past.items()}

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
