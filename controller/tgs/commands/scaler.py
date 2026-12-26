"""The scaler: every ten seconds it reads the settings, looks, decides, acts and logs."""

from __future__ import annotations

import dataclasses
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..connections.demand import Demand
from ..connections.observer import MachineError, NotSure, Observer
from ..decisions.decide import Plan, decide
from ..fleet import Action, SetRoute
from ..settings import Company, SettingsError, load_company, load_deployments, managed

ROUND_S = 10
MINUTE = timedelta(minutes=1)


class Scaler:
    def __init__(self, settings: Path, observer: Observer, demand: Demand):
        self._settings, self._observer, self._demand = settings, observer, demand
        self._acted: list[datetime] = []  # when it started or stopped a copy in the last minute
        self._last_entry: dict | None = None

    def round(self, now: datetime) -> dict | None:
        """One look and its actions. Returns what to log; None when nothing changed."""
        try:
            company = load_company(self._settings / "company.yaml")
            records = load_deployments(self._settings / "deployments.yaml", company)
            if company.scaler.mode == "pause":
                return self._new({"mode": "pause"})
            if not managed(records):
                return self._new({"no action": "no record has `copies`"})
            fleet = self._observer.fleet(company, records, now)
        except (SettingsError, NotSure) as error:
            return self._new({"no action": str(error)})
        entry: dict = {"mode": company.scaler.mode}
        if fleet.errors:
            entry["no answer"] = fleet.errors
        needs, error = self._demand.needs(company, records, now)
        if error:
            entry["metrics"] = error
        plan = decide(company, managed(records), needs, fleet)
        if company.scaler.mode == "act":
            entry["actions"] = self._act(company, plan, now)
        else:
            entry["actions"] = [_describe(action) for action in plan.first(company.scaler.actions_per_minute)]
        if plan.no_room:
            entry["no room"] = dict(plan.no_room)
        return self._new(entry) or (entry if plan.no_room else None)  # a shortage is logged for as long as it lasts

    def _new(self, entry: dict) -> dict | None:
        if entry == self._last_entry:
            return None
        self._last_entry = entry
        return entry

    def _act(self, company: Company, plan: Plan, now: datetime) -> list[dict]:
        self._acted = [at for at in self._acted if now - at < MINUTE]
        results = []
        for action in plan.first(max(0, company.scaler.actions_per_minute - len(self._acted))):
            if not isinstance(action, SetRoute):
                self._acted.append(now)
            result = _describe(action)
            try:
                if log := self._observer.act(company, action):
                    result["log"] = log
            except MachineError as error:  # the next round sees the real state and tries again
                result["error"] = str(error)
            results.append(result)
        return results


def _describe(action: Action) -> dict:
    return {"do": type(action).__name__.lower(), **dataclasses.asdict(action)}


def main(settings: Path) -> int:
    scaler = Scaler(settings, Observer(), Demand())
    while True:
        started = time.monotonic()
        now = datetime.now(UTC)
        entry = scaler.round(now)
        if entry is not None:
            print(json.dumps({"time": now.isoformat(timespec="seconds"), **entry}), flush=True)
        time.sleep(max(0.0, ROUND_S - (time.monotonic() - started)))
