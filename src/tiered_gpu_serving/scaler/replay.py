"""Run past traffic through the scaler's rules on a simulated fleet, to see what it would save."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from .. import rules
from ..settings import Company, Deployment
from . import history
from .decide import Action, Copy, Fleet, Load, Plan, Route, SetRoute, Start, decide


@dataclass
class SimulatedFleet:
    """Copies become ready one copy start after they were started. Every machine begins empty."""

    company: Company
    deployments: dict[str, Deployment]
    minute: int = 0
    down: set[str] = field(default_factory=set)  # failed machines
    copies: dict[tuple[str, str, int], tuple[Copy, int]] = field(default_factory=dict)  # copy, minute it is ready
    routes: dict[str, Route] = field(default_factory=dict)

    def see(self) -> Fleet:
        copies = [
            replace(copy, state="ready" if ready_at <= self.minute else "starting", in_progress=0)
            for copy, ready_at in self.copies.values()
            if copy.machine not in self.down
        ]
        free = {
            name: tuple(g for g in m.scaler_gpus if not any(c.machine == name and g in c.gpus for c in copies))
            for name, m in self.company.machines.items()
            if m.scaler_gpus and name not in self.down
        }
        return Fleet(tuple(copies), free, frozenset(), (self.routes,))

    def do(self, action: Action) -> None:
        if isinstance(action, SetRoute):
            self.routes = self.routes | {action.deployment: Route(frozenset(action.urls), action.limit)}
        elif isinstance(action, Start):
            minutes = math.ceil((self.deployments[action.deployment].copy_start_s or 0) / 60)
            url = f"http://{self.company.machines[action.machine].address}:{action.port}"
            copy = Copy(action.deployment, action.number, action.machine, action.gpus, action.port, url, "starting")
            self.copies[action.deployment, action.machine, action.number] = (copy, self.minute + minutes)
        else:
            del self.copies[action.deployment, action.machine, action.number]

    def fail(self, machine: str) -> None:
        self.down.add(machine)
        self.copies = {key: value for key, value in self.copies.items() if key[1] != machine}

    def step(self, floors: dict[str, int], loads: dict[str, Load]) -> Plan:
        plan = decide(self.company, self.deployments, floors, loads, self.see())
        for action in plan.actions:
            self.do(action)
        self.minute += 1
        return plan

    def serving(self, deployment: str) -> int:
        urls = self.routes[deployment].urls if deployment in self.routes else frozenset()
        return sum(copy.url in urls and ready_at <= self.minute for copy, ready_at in self.copies.values())

    def held(self, deployment: str) -> int:
        return sum(copy.deployment == deployment for copy, _ in self.copies.values())


@dataclass
class Result:
    floor: rules.Floor
    held_minutes: int = 0  # copies × minutes
    highest: int = 0
    starts: int = 0
    over_capacity: int = 0  # minutes with more demand than the serving copies can take
    no_room: int = 0


def replay(company: Company, deployments: dict[str, Deployment], past: dict[str, rules.Traffic]) -> dict[str, Result]:
    rule = company.scaler
    results = {n: Result(rules.measured_floor(deployments[n], past[n], rule.add_at_load)) for n in past}
    floors = {name: result.floor.copies for name, result in results.items()}
    demands = {name: history.demands(deployments[name], traffic) for name, traffic in past.items()}
    fleet = SimulatedFleet(company, deployments)
    longest_start = max((deployments[name].copy_start_s or 0) / 60 for name in past)
    for _ in range(math.ceil(longest_start) + sum(floors.values()) + 2):
        fleet.step(floors, {})  # start the floors before the clock runs
    for minute in range(max(map(len, demands.values()))):
        window = slice(max(0, minute - rule.remove_after_minutes), minute + 1)
        plan = fleet.step(floors, {name: history.load(values[window]) for name, values in demands.items()})
        started = Counter(action.deployment for action in plan.actions if isinstance(action, Start))
        for name, result in results.items():
            held = fleet.held(name)
            result.held_minutes += held
            result.highest = max(result.highest, held)
            result.starts += started[name]
            result.over_capacity += demands[name][minute] > fleet.serving(name)  # False when unknown
            result.no_room += plan.no_room[name] > 0
    return results


def main(company: Company, deployments: dict[str, Deployment], days: int) -> int:
    end = datetime.now(UTC).replace(second=0, microsecond=0)
    past = history.traffic(company, end - timedelta(days=days), end)
    if not past:
        print("The scaler's list is empty: add deployments to scaler.deployments in company.yaml.")
        return 1
    print(render(company, deployments, past, replay(company, deployments, past)))
    return 0


def render(
    company: Company, deployments: dict[str, Deployment], past: dict[str, rules.Traffic], results: dict[str, Result]
) -> str:
    minutes = max(len(traffic.rps) for traffic in past.values())
    columns = "{:<28}{:>7}{:>7}{:>9}{:>9}{:>8}{:>15}{:>9}"
    lines = [
        f"Replay of {minutes / 1440:.1f} days. Copies, then minutes:",
        columns.format("deployment", "today", "floor", "average", "highest", "starts", "over capacity", "no room"),
    ]
    saved: Counter[str] = Counter()
    for name, r in results.items():
        d, average = deployments[name], r.held_minutes / minutes
        today = len(d.placed_on)
        saved[d.gpu_type] += (today - average) * d.gpus_per_copy
        row = (name, today, r.floor.copies, f"{average:.1f}", r.highest, r.starts, r.over_capacity, r.no_room)
        lines.append(columns.format(*row))
        if past[name].known_minutes < minutes:
            lines.append(f"  metrics for {past[name].known_minutes / minutes:.0%} of the minutes")
    for gpu_type, gpus in saved.items():
        lines.append(f"{gpu_type}: on average {abs(gpus):.1f} GPUs {'fewer' if gpus >= 0 else 'more'} than today")
    return "\n".join(lines)
