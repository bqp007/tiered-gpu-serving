"""Run past traffic through the scaler's rules on a simulated fleet, to see what it would save."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from ..connections import prometheus, routes
from ..decisions.copies import Need, Past, measured_floor, need_of, recent_minutes
from ..decisions.decide import Plan, decide
from ..decisions.traffic import MINUTES_A_DAY, Traffic
from ..fleet import Action, Copy, Fleet, Route, SetRoute, Start, free_devices
from ..settings import Company, ScaledDeployment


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
        taken: dict[str, set[str]] = {name: set() for name in self.company.machines}
        for copy in copies:
            taken[copy.machine].update(copy.devices)
        free = free_devices(self.company, taken)
        sleeping = frozenset(name for name, d in self.deployments.items() if d.sleep_groups)
        return Fleet(tuple(copies), free, frozenset(), frozenset(), (self.routes,), sleeping=sleeping)

    def do(self, action: Action) -> None:
        if isinstance(action, SetRoute):
            route = routes.wanted(self.company, self.deployments[action.deployment], action.urls)
            self.routes = self.routes | {action.deployment: route}
        elif isinstance(action, Start):
            minutes = math.ceil(self.deployments[action.deployment].copy_start_s / 60)
            url = self.company.url(action.machine, action.devices[0])
            copy = Copy(action.deployment, action.machine, action.devices, url, "starting")
            self.copies[action.machine, action.devices[0]] = (copy, self.minute + minutes)
        else:
            del self.copies[action.machine, action.device]

    def step(self, needs: dict[str, Need]) -> Plan:
        plan = decide(self.company, self.deployments, needs, self.see())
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
    floor: int
    needed: list[int] = field(default_factory=list)  # copies, in each minute
    starts: int = 0
    over_capacity: int = 0  # minutes with more demand than the serving copies can take
    no_room: int = 0


def replay(company: Company, deployments: dict[str, ScaledDeployment], past: dict[str, Traffic]) -> dict[str, Result]:
    """The first days of a deployment, in which all planned copies run, are over here. Past waiting does not count: it
    depends on the copies of that time."""
    rule = company.scaler
    past = {name: replace(traffic, wait_s=[math.nan] * len(traffic.rps)) for name, traffic in past.items()}
    results = {n: Result(measured_floor(deployments[n], past[n], rule.add_at_load)) for n in past}
    demands = {name: traffic.demands(deployments[name].average_rps) for name, traffic in past.items()}

    def needs(minute: int | None = None) -> dict[str, Need]:
        """As the scaler finds them in that minute; without one, as if it had no metrics."""
        recent = {} if minute is None else {n: t.until(minute, recent_minutes(rule)) for n, t in past.items()}
        return {n: need_of(company, d, Past(results[n].floor), recent.get(n)) for n, d in deployments.items()}

    fleet = SimulatedFleet(company, deployments)
    longest_start = max(deployments[name].copy_start_s / 60 for name in past)
    # Before the clock runs, the copies start: one action in each minute at least, then the last copy and its route.
    for _ in range(sum(need.ceiling for need in needs().values()) + math.ceil(longest_start) + 2):
        fleet.step(needs())
    for minute in range(recent_minutes(rule), max(map(len, demands.values()))):  # the first look back is whole
        plan = fleet.step(needs(minute))
        started = Counter(action.deployment for action in plan.actions if isinstance(action, Start))
        for name, result in results.items():
            result.needed.append(plan.needed[name])
            result.starts += started[name]
            serving = fleet.serving(name) or bool(deployments[name].sleep_groups)  # without a copy, it shares a GPU
            result.over_capacity += demands[name][minute] > serving  # False when unknown
            result.no_room += plan.no_room[name] > 0
    return results


def main(company: Company, deployments: dict[str, ScaledDeployment]) -> int:
    end = datetime.now(UTC).replace(second=0, microsecond=0)
    past = prometheus.traffic(company, deployments, end - timedelta(company.placement.history_days), end)
    if not past:
        print("The scaler has nothing to do: no record has `copies: auto`.")
        return 1
    today = prometheus.average_copies(company, deployments)
    print(render(company, deployments, today, past, replay(company, deployments, past)))
    return 0


def render(
    company: Company,
    deployments: dict[str, ScaledDeployment],
    today: dict[str, float],
    past: dict[str, Traffic],
    results: dict[str, Result],
) -> str:
    minutes = max(len(traffic.rps) for traffic in past.values())
    columns = "{:<28}{:>9}{:>7}{:>9}{:>9}{:>8}{:>15}{:>9}"
    lines = [
        f"Replay of {minutes / MINUTES_A_DAY:.1f} days. Copies today, and those that the traffic needs. Then minutes:",
        columns.format("deployment", "today", "floor", "average", "highest", "starts", "over capacity", "no room"),
    ]
    saved: Counter[str] = Counter()
    for name, r in results.items():
        d, average = deployments[name], sum(r.needed) / len(r.needed)
        if name in today:
            saved[d.device_kind] += (today[name] - average) * d.gpus_per_copy
        measured = f"{today[name]:.1f}" if name in today else "unknown"
        row = (name, measured, r.floor, f"{average:.1f}", max(r.needed), r.starts, r.over_capacity, r.no_room)
        lines.append(columns.format(*row))
        if past[name].known_minutes < minutes:
            lines.append(f"  metrics for {past[name].known_minutes / minutes:.0%} of the minutes")
    for kind, count in saved.items():
        what = "GPUs" if kind in company.gpu_types else "slices"
        lines.append(
            f"{kind}: needed on average {abs(count):.1f} {what} {'fewer' if count >= 0 else 'more'} than today"
        )
    return "\n".join(lines)
