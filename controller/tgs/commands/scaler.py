"""The scaler: each minute it reads the settings, looks, decides, acts and logs."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..connections import prometheus
from ..connections.observer import MachineError, NotSure, Observer
from ..connections.prometheus import PrometheusError
from ..decisions.copies import Past, measured_floor, need_of
from ..decisions.decide import Plan, decide
from ..decisions.traffic import Traffic
from ..fleet import Action
from ..settings import (
    Company,
    ManagedDeployment,
    ScaledDeployment,
    SettingsError,
    load_company,
    load_deployments,
    managed,
    scaled,
)

ROUND_S = 60
PAST_EVERY = timedelta(days=1)
ReadTraffic = Callable[[Company, Iterable[str], datetime, datetime], dict[str, Traffic]]


class Scaler:
    def __init__(self, settings: Path, observer: Observer, read_traffic: ReadTraffic = prometheus.traffic):
        self._settings, self._observer, self._read_traffic = settings, observer, read_traffic
        self._past: dict[str, Past] = {}
        self._past_at = datetime.min.replace(tzinfo=UTC)
        self._past_for: dict[str, ScaledDeployment] = {}  # the records it was measured for
        self._past_rule: tuple = ()  # the settings it was measured with
        self._last_entry: dict | None = None

    def round(self, now: datetime) -> dict | None:
        """One minute. Returns what to log; None when nothing changed."""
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
        try:
            self._measure_past(company, scaled(records), now)
        except PrometheusError as error:  # what was measured before stays
            entry["metrics"] = str(error)
        deployments = managed(records)
        recent: dict[str, Traffic] = {}
        try:
            recent = self._recent(company, deployments, now)
        except PrometheusError as error:  # no copy is removed, and failed ones are replaced
            entry["metrics"] = str(error)
        needs = {
            # The past counts only for the record it was measured for.
            name: need_of(company, d, self._past[name] if self._past_for.get(name) == d else Past(), recent.get(name))
            for name, d in deployments.items()
        }
        plan = decide(company, deployments, needs, fleet)
        if company.scaler.mode == "act":
            entry["actions"] = self._act(company, plan)
        else:
            entry["actions"] = [_describe(action) for action in plan.first(company.scaler.actions_per_minute)]
        if plan.no_room:
            entry["no room"] = dict(plan.no_room)
        return self._new(entry) or (entry if plan.no_room else None)  # every minute without room is counted

    def _new(self, entry: dict) -> dict | None:
        if entry == self._last_entry:
            return None
        self._last_entry = entry
        return entry

    def _measure_past(self, company: Company, deployments: dict[str, ScaledDeployment], now: datetime) -> None:
        days, load = rule = (company.placement.history_days, company.scaler.add_at_load)
        if (deployments, rule) == (self._past_for, self._past_rule) and now - self._past_at < PAST_EVERY:
            return
        self._past = dict.fromkeys(deployments, Past())
        if days:
            traffic = self._read_traffic(company, deployments, now - timedelta(days), now)
            self._past = {
                name: Past(measured_floor(d, traffic[name], load), is_new=not traffic[name].complete)
                for name, d in deployments.items()
            }
        self._past_for, self._past_rule, self._past_at = deployments, rule, now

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


def _describe(action: Action) -> dict:
    return {"do": type(action).__name__.lower(), **dataclasses.asdict(action)}


def main(settings: Path) -> int:
    scaler = Scaler(settings, Observer())
    while True:
        started = time.monotonic()
        now = datetime.now(UTC)
        entry = scaler.round(now)
        if entry is not None:
            print(json.dumps({"time": now.isoformat(timespec="seconds"), **entry}), flush=True)
        time.sleep(max(0.0, ROUND_S - (time.monotonic() - started)))
