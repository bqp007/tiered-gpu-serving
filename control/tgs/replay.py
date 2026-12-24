"""Run past traffic through the scaler's rules on a simulated fleet, to see what it would save."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from . import prometheus
from .copies import Bounds, Floor, bounds, measured_floor, too_busy_to_share
from .decide import Action, Copy, Fleet, Load, Plan, Route, SetRoute, Start, decide
from .settings import Company, ScaledDeployment
from .traffic import Traffic


@dataclass
class SimulatedFleet:
    """Copies become ready one copy start after they were started. Every machine begins empty."""

    company: Company
    deployments: dict[str, ScaledDeployment]
    minute: int = 0
    copies: dict[tuple[str, str], tuple[Copy, int]] = field(default_factory=dict)  # by machine and first device
    routes: dict[str, Route] = field(default_factory=dict)

    def see(self) -> Fleet:
        copies = [
            replace(copy, state="ready" if ready_at <= self.minute else "starting", in_progress=0)
            for copy, ready_at in self.copies.values()
        ]
        used = {(copy.machine, device) for copy in copies for device in copy.devices}
        free: dict[tuple[str, str], tuple[str, ...]] = {}
        for name, machine in self.company.machines.items():
            for device, kind in machine.devices.items():
                free[name, kind] = (*free.get((name, kind), ()), *([] if (name, device) in used else [device]))
        sleeping = frozenset(name for name, d in self.deployments.items() if d.sleep_groups)
        return Fleet(tuple(copies), free, frozenset(), frozenset(), (self.routes,), sleeping=sleeping)

    def do(self, action: Action) -> None:
        if isinstance(action, SetRoute):
            sleeping = bool(self.deployments[action.deployment].sleep_groups)
            self.routes = self.routes | {action.deployment: Route(frozenset(action.urls), action.limit, sleeping)}
        elif isinstance(action, Start):
            minutes = math.ceil(self.deployments[action.deployment].copy_start_s / 60)
            address, port = self.company.machines[action.machine].address, self.company.port(action.devices[0])
            copy = Copy(action.deployment, action.machine, action.devices, f"http://{address}:{port}", "starting")
            self.copies[action.machine, action.devices[0]] = (copy, self.minute + minutes)
        else:
            del self.copies[action.machine, action.device]

    def step(self, limits: dict[str, Bounds], loads: dict[str, Load]) -> Plan:
        plan = decide(self.company, self.deployments, limits, loads, self.see())
        plan = replace(plan, actions=plan.first(self.company.scaler.actions_per_minute))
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
    floor: Floor
    held_minutes: int = 0  # copies × minutes
    highest: int = 0
    starts: int = 0
    over_capacity: int = 0  # minutes with more demand than the serving copies can take
    no_room: int = 0


def replay(company: Company, deployments: dict[str, ScaledDeployment], past: dict[str, Traffic]) -> dict[str, Result]:
    rule = company.scaler
    results = {n: Result(measured_floor(deployments[n], past[n], rule.add_at_load)) for n in past}
    demands = {name: traffic.demands(deployments[name].capacity) for name, traffic in past.items()}

    def limits(minute: int) -> dict[str, Bounds]:
        found = {}
        for name, d in deployments.items():
            recent = past[name].before(minute + 1, rule.remove_after_minutes)
            found[name] = bounds(d, results[name].floor.copies, too_busy_to_share(company, recent))
        return found

    fleet = SimulatedFleet(company, deployments)
    longest_start = max(deployments[name].copy_start_s / 60 for name in past)
    for _ in range(math.ceil(longest_start) + sum(result.floor.copies for result in results.values()) + 2):
        fleet.step(limits(0), {})  # start the floors before the clock runs
    for minute in range(max(map(len, demands.values()))):
        window = slice(max(0, minute - rule.remove_after_minutes), minute + 1)
        plan = fleet.step(limits(minute), {name: Load.of(values[window]) for name, values in demands.items()})
        started = Counter(action.deployment for action in plan.actions if isinstance(action, Start))
        for name, result in results.items():
            held = fleet.held(name)
            result.held_minutes += held
            result.highest = max(result.highest, held)
            result.starts += started[name]
            serving = fleet.serving(name) or bool(deployments[name].sleep_groups)  # without a copy, it shares a GPU
            result.over_capacity += demands[name][minute] > serving  # False when unknown
            result.no_room += plan.no_room[name] > 0
    return results


def main(company: Company, deployments: dict[str, ScaledDeployment], days: int) -> int:
    end = datetime.now(UTC).replace(second=0, microsecond=0)
    past = prometheus.traffic(company, deployments, end - timedelta(days=days), end)
    if not past:
        print("The scaler has nothing to do: no record has `copies: auto`.")
        return 1
    print(render(company, deployments, past, replay(company, deployments, past)))
    return 0


def render(
    company: Company,
    deployments: dict[str, ScaledDeployment],
    past: dict[str, Traffic],
    results: dict[str, Result],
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
