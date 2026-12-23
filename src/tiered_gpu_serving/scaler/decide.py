"""What the scaler does this minute, as a pure function of what it sees."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from .. import rules
from ..settings import Company, Deployment

# --- What the scaler sees ---------------------------------------------------


@dataclass(frozen=True)
class Copy:
    deployment: str
    number: int
    machine: str
    gpus: tuple[int, ...]
    port: int
    url: str
    state: Literal["ready", "starting", "failed"]
    in_progress: float | None = None  # requests inside it; None: it did not answer this minute


@dataclass(frozen=True)
class Route:
    """The copy list of one deployment, as one Traefik instance has it."""

    urls: frozenset[str]
    limit: int | None  # requests in progress
    up: frozenset[str] = field(default=frozenset(), compare=False)  # the URLs that pass Traefik's health check


@dataclass(frozen=True)
class Fleet:
    copies: tuple[Copy, ...]  # on the machines that answer
    free_gpus: Mapping[str, tuple[int, ...]]  # per machine that answers: its unused scaler_gpus
    unsure: frozenset[str]  # machines that missed a check, but not enough of them to count as failed
    routes: tuple[Mapping[str, Route] | None, ...]  # per Traefik instance; None: it did not answer

    def listed_urls(self, deployment: str) -> set[str]:
        return {url for routes in self.routes if routes and deployment in routes for url in routes[deployment].urls}


@dataclass(frozen=True)
class Load:
    """Demand in copies' worth of work. None: the metrics are missing or old."""

    now: float | None = None
    highest: float | None = None  # of the last remove_after_minutes


# --- What it does -----------------------------------------------------------


@dataclass(frozen=True)
class SetRoute:
    deployment: str
    urls: tuple[str, ...]
    limit: int
    reason: str


@dataclass(frozen=True)
class Start:
    deployment: str
    number: int
    machine: str
    gpus: tuple[int, ...]
    port: int
    reason: str


@dataclass(frozen=True)
class Stop:
    deployment: str
    number: int
    machine: str
    reason: str


Action = SetRoute | Start | Stop


@dataclass
class Plan:
    actions: list[Action] = field(default_factory=list)
    no_room: Counter[str] = field(default_factory=Counter)  # deployment → copies it needs and cannot get


# --- The decision -----------------------------------------------------------


@dataclass(frozen=True, order=True)
class _Missing:
    """One copy to start. The order of the fields is the order in which missing copies are placed."""

    rank: int  # 0: covered floor, 1: other floor, 2: above the floor
    priority: int
    above_floor: int
    deployment: str
    reason: str = field(compare=False)
    new_machine: bool = field(default=False, compare=False)  # only where the deployment has no copy


def decide(
    company: Company,
    deployments: Mapping[str, Deployment],
    floors: Mapping[str, int],
    loads: Mapping[str, Load],
    fleet: Fleet,
) -> Plan:
    plan = Plan()
    repairs: list[Stop] = []
    drained: list[Stop] = []
    missing: list[_Missing] = []
    for name in company.scaler.deployments:
        deployment, load = deployments[name], loads.get(name, Load())
        group = _Copies.of(name, fleet, company)
        want = wanted_copies(company, deployment, floors[name], load, group.held)
        added = group.waiting[: max(0, want - group.running)]
        if not added and deployment.outage_accepted is False and len(group.machines_serving) == 1:
            added = [c for c in group.waiting if c.machine not in group.machines_serving][:1]
        removed = _copy_to_remove(deployment, group.serving) if group.running > want else None
        route = _route(deployment, group, added, removed, want, _why(load, want, floors[name]))
        if route and _differs(route, fleet):
            plan.actions.append(route)

        repairs += [Stop(name, c.number, c.machine, "failed its checks") for c in group.failed]
        if load.now is not None and None not in fleet.routes:
            surplus = [c for c in group.waiting if c not in added and c.in_progress == 0]
            drained += [Stop(name, c.number, c.machine, "left the copy list, no requests") for c in surplus]
        for count in range(group.held + 1, want + 1):
            missing.append(_missing(company, deployment, floors[name], count, _why(load, want, floors[name])))
        if deployment.outage_accepted is False and group.held >= want and len(group.machines) == 1:
            # Both copies went to one machine while the others were full. Low load removes the extra copy later.
            missing.append(_Missing(0, deployment.priority or 3, 0, name, "all copies on one machine", True))
    starts = _place(company, deployments, floors, fleet, sorted(missing), plan.no_room)
    # Repairs free GPUs, starts serve users, drained copies can wait a minute.
    plan.actions += [*repairs, *starts, *drained][: company.scaler.actions_per_minute]
    return plan


def wanted_copies(company: Company, deployment: Deployment, floor: int, load: Load, held: int) -> int:
    """Up at 70% load, down by one after 30 minutes under 30%.

    `held` counts the copies that start or drain too. So a copy that is ready just after a peak still
    serves, and a draining copy returns to the list when the load does.
    """
    rule = company.scaler
    if load.now is None:
        return max(held, floor)
    want = held
    needed = rules.copies_for(load.now, rule.add_at_load)
    if needed > held:
        want = needed
    elif load.highest is not None and load.highest < rule.remove_below_load * held:
        want = held - 1
    return min(max(want, floor), rules.ceiling(deployment, floor))


@dataclass
class _Copies:
    """One deployment's copies by role."""

    serving: list[Copy] = field(default_factory=list)  # ready and in the copy list
    waiting: list[Copy] = field(default_factory=list)  # ready, not in the list: new, or draining
    starting: list[Copy] = field(default_factory=list)
    failed: list[Copy] = field(default_factory=list)
    unsure_urls: list[str] = field(default_factory=list)  # listed, on a machine that missed a check
    away_urls: list[str] = field(default_factory=list)  # listed, on a failed machine
    foreign_urls: list[str] = field(default_factory=list)  # listed, but no copy that the scaler knows

    @property
    def running(self) -> int:
        return len(self.serving) + len(self.unsure_urls)

    @property
    def machines_serving(self) -> set[str]:
        return {c.machine for c in self.serving} | set(self.unsure_urls)

    @property
    def machines(self) -> set[str]:
        return self.machines_serving | {c.machine for c in [*self.waiting, *self.starting]}

    @property
    def held(self) -> int:
        return self.running + len(self.waiting) + len(self.starting)

    @staticmethod
    def of(name: str, fleet: Fleet, company: Company) -> _Copies:
        group = _Copies()
        listed = fleet.listed_urls(name)
        for copy in sorted(fleet.copies, key=lambda c: (c.machine, c.number)):
            if copy.deployment != name:
                continue
            listed_here = copy.url in listed
            listed.discard(copy.url)
            if copy.state == "failed":
                group.failed.append(copy)
            elif copy.state == "starting":
                group.starting.append(copy)
            elif listed_here:
                group.serving.append(copy)
            elif copy.in_progress is not None:
                group.waiting.append(copy)
        machine_at = {machine.address: name for name, machine in company.machines.items()}
        for url in sorted(listed):
            machine = machine_at.get(urlsplit(url).hostname or "")
            if machine in fleet.unsure:
                group.unsure_urls.append(url)
            elif machine is not None and machine not in fleet.free_gpus:
                group.away_urls.append(url)
            else:
                group.foreign_urls.append(url)
        return group


def _copy_to_remove(deployment: Deployment, serving: list[Copy]) -> Copy | None:
    """The copy with the fewest requests, never one that leaves a no-outage deployment on a single machine."""

    def allowed(copy: Copy) -> bool:
        left = {c.machine for c in serving if c is not copy}
        return deployment.outage_accepted is not False or len(left) >= min(2, len({c.machine for c in serving}))

    known = [c for c in serving if c.in_progress is not None and allowed(c)]
    return min(known, key=lambda c: c.in_progress or 0, default=None)


def _route(
    deployment: Deployment, group: _Copies, added: list[Copy], removed: Copy | None, want: int, reason: str
) -> SetRoute | None:
    urls = [c.url for c in [*group.serving, *added] if c is not removed] + group.unsure_urls
    if len(urls) < want:
        urls += group.foreign_urls  # copies started by hand serve until the scaler's own ones do
    if not urls or deployment.capacity is None:
        return None  # an empty list would take the deployment's host name away
    limit = len(urls) * deployment.capacity.concurrent
    # Traefik's health check skips the entries of a failed machine, and uses them again when it returns.
    return SetRoute(deployment.name, tuple(sorted(urls + group.away_urls)), limit, reason)


def _differs(route: SetRoute, fleet: Fleet) -> bool:
    wanted = Route(frozenset(route.urls), route.limit)
    return any(routes is not None and routes.get(route.deployment) != wanted for routes in fleet.routes)


def _why(load: Load, want: int, floor: int) -> str:
    demand = "unknown" if load.now is None else f"{load.now:.2f}"
    highest = "unknown" if load.highest is None else f"{load.highest:.2f}"
    return f"demand {demand} copies, highest {highest}, floor {floor}, wants {want}"


# --- Placement --------------------------------------------------------------


def covered(company: Company, deployment: Deployment) -> bool:
    return company.scaler.headroom_scope == "all" or deployment.outage_accepted is False


def _missing(company: Company, deployment: Deployment, floor: int, count: int, reason: str) -> _Missing:
    above = max(0, count - floor)
    rank = 2 if above else 0 if covered(company, deployment) else 1
    return _Missing(rank, deployment.priority or 3, above, deployment.name, reason)


def _place(
    company: Company,
    deployments: Mapping[str, Deployment],
    floors: Mapping[str, int],
    fleet: Fleet,
    missing: list[_Missing],
    no_room: Counter[str],
) -> Iterator[Start]:
    free = {machine: list(gpus) for machine, gpus in fleet.free_gpus.items()}
    gpu_types = {name: machine.gpu_type for name, machine in company.machines.items()}
    placed = Counter((c.deployment, c.machine) for c in fleet.copies if c.state != "failed")
    numbers = {(c.deployment, c.machine, c.number) for c in fleet.copies}
    ports = {(c.machine, c.port) for c in fleet.copies}

    def keeps_headroom(taken_on: str, gpus: int) -> bool:
        left = {m: len(g) - (gpus if m == taken_on else 0) for m, g in free.items()}
        needs: dict[str, list[rules.Need]] = {}
        for failed in free:
            for name in company.scaler.deployments:
                d = deployments[name]
                elsewhere = sum(n for (other, m), n in placed.items() if other == name and m != failed)
                if covered(company, d) and placed[name, failed]:
                    lost = min(placed[name, failed], max(0, floors[name] - elsewhere))
                    needs.setdefault(failed, []).extend([rules.Need(d.gpu_type, d.gpus_per_copy)] * lost)
        return rules.survives_any_failure(needs, left, gpu_types)

    for need in missing:
        d = deployments[need.deployment]
        machines = [m for m, gpus in free.items() if gpu_types[m] == d.gpu_type and len(gpus) >= d.gpus_per_copy]
        if need.new_machine:
            machines = [m for m in machines if not placed[d.name, m]]
        if need.rank > 0:  # only covered floors may use the headroom
            machines = [m for m in machines if keeps_headroom(m, d.gpus_per_copy)]
        if not machines:
            no_room[d.name] += 1
            continue
        # Copies of one deployment on different machines first, then the machine it fills best.
        machine = min(machines, key=lambda m: (placed[d.name, m], len(free[m]), m))
        gpus = tuple(free[machine][: d.gpus_per_copy])
        del free[machine][: d.gpus_per_copy]
        number = next(n for n in range(1, 1000) if (d.name, machine, n) not in numbers)
        rule = company.scaler
        port = next((p for p in range(rule.first_port, rule.last_port + 1) if (machine, p) not in ports), None)
        if port is None:
            no_room[d.name] += 1
            continue
        placed[d.name, machine] += 1
        numbers.add((d.name, machine, number))
        ports.add((machine, port))
        yield Start(d.name, number, machine, gpus, port, need.reason)
