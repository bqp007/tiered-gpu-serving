"""The next steps from what runs to what should run, as a pure function: for the scaler, `tgs apply` and the replay."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal
from urllib.parse import urlsplit

from . import copies
from .copies import Bounds
from .settings import Company, Deployment, ManagedDeployment, managed

LATEST_MINUTES = 3  # an older last value counts as missing


# --- What it sees ---------------------------------------------------


@dataclass(frozen=True)
class Copy:
    deployment: str
    machine: str
    devices: tuple[str, ...]  # GPUs, or one slice. The first one identifies the copy on its machine
    url: str
    state: Literal["ready", "starting", "failed"]
    in_progress: float | None = None  # requests inside it; None: it did not answer this minute
    current: bool = True  # False: its compose file has changed since it started


@dataclass(frozen=True)
class Route:
    """Where one Traefik instance sends a deployment's requests: its copies with devices of their own."""

    urls: frozenset[str]
    limit: int | None  # requests in progress
    sleeping: bool = False  # what these copies cannot take goes to its copies in sleep groups


@dataclass(frozen=True)
class Fleet:
    copies: tuple[Copy, ...]  # on the machines that answer
    free: Mapping[tuple[str, str], tuple[str, ...]]  # unused devices, by machine that answers and kind
    unsure: frozenset[str]  # machines that do not answer, but not for long enough to count as failed
    failed: frozenset[str]  # machines that have not answered for long enough
    routes: tuple[Mapping[str, Route] | None, ...]  # per Traefik instance; None: it did not answer
    reached: frozenset[str] = frozenset()  # listed URLs whose health check in Traefik is good
    doubtful: frozenset[tuple[str, str]] = frozenset()  # machine and device where a copy did not start
    sleeping: frozenset[str] = frozenset()  # deployments with a copy in a sleep group that can answer


@dataclass(frozen=True)
class Load:
    """Demand in copies' worth of work. None: the metrics are missing or old."""

    now: float | None = None
    highest: float | None = None  # of the last remove_after_minutes

    @staticmethod
    def of(window: Sequence[float]) -> Load:
        """The load at the end of a window of demands. A gap before the latest minutes blocks a removal."""
        recent = [v for v in window[-LATEST_MINUTES:] if not math.isnan(v)]
        earlier = window[:-LATEST_MINUTES]
        if not recent:
            return Load()
        return Load(recent[-1], None if any(map(math.isnan, earlier)) else max([*earlier, *recent]))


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
    machine: str
    devices: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Stop:
    deployment: str
    machine: str
    device: str  # the copy's first one
    reason: str


Action = SetRoute | Start | Stop


@dataclass(frozen=True)
class Plan:
    actions: list[Action]
    no_room: Counter[str]  # deployment → copies it needs and cannot get

    def first(self, count: int) -> list[Action]:
        """All changes of routes, and the first `count` starts and stops."""
        routes = [a for a in self.actions if isinstance(a, SetRoute)]
        return routes + [a for a in self.actions if not isinstance(a, SetRoute)][:count]


# --- The decision -----------------------------------------------------------


@dataclass(frozen=True, order=True)
class _Missing:
    """One copy to start. The order of the fields is the order in which missing copies are placed."""

    rank: int  # 0: covered floor, 1: other floor, 2: above the floor, 3: replaces an old version, 4: lent to a sleeper
    priority: int
    above_floor: int
    deployment: str
    reason: str = field(compare=False)
    new_machine: bool = field(default=False, compare=False)  # only where the deployment has no copy


def decide(
    company: Company,
    deployments: Mapping[str, ManagedDeployment],
    bounds: Mapping[str, Bounds],
    loads: Mapping[str, Load],
    fleet: Fleet,
) -> Plan:
    fleet = replace(fleet, copies=tuple(_judged(c, company, deployments) for c in fleet.copies))
    changes: list[Action] = []
    repairs: list[Action] = []
    drained: list[Action] = []
    missing: list[_Missing] = []
    for name, d in deployments.items():
        load, bound = loads.get(name, Load()), bounds[name]
        two_machines = copies.least_copies(d) == 2
        group = _Copies.of(name, fleet, company)
        want = wanted_copies(company, bound, load, group.held - group.replacements)
        if want == 0 and group.running and name not in fleet.sleeping:
            want = 1  # the last copy leaves only when a sleeping one can answer
        # The best copy to add is of the current version, on a machine where no other copy serves.
        ready = sorted(group.waiting, key=lambda c: (not c.current, c.machine in group.machines_serving))
        added = ready[: max(0, want - group.running)]
        rolls_out = any(not c.current for c in group.serving)
        if rolls_out and not added:
            added = [c for c in group.waiting if c.current][:1]
        if not added and two_machines and len(group.machines_serving) == 1:
            added = [c for c in group.waiting if c.current and c.machine not in group.machines_serving][:1]
        removed = None
        if group.running + (len(added) if rolls_out else 0) > want:
            removed = _copy_to_remove(d, group.serving, added)
        reason = _why(load, want, bound)
        route = _route(d, group, added, removed, want, reason)
        if _differs(route, bool(d.sleep_groups), fleet):
            changes.append(route)

        repairs += [Stop(name, c.machine, c.devices[0], "failed its checks") for c in group.failed]
        if None not in fleet.routes:
            surplus = [c for c in group.waiting if c not in added and c.in_progress == 0]
            drained += [Stop(name, c.machine, c.devices[0], "left the route, no requests") for c in surplus]
        floor_rank = 0 if copies.covered(company, d) else 1
        for count in range(group.held + 1, want + 1):
            above = max(0, count - bound.floor)
            rank = 4 if d.tier == "sleep_group" else 2 if above else floor_rank
            missing.append(_Missing(rank, d.priority, above, name, reason))
        if rolls_out and group.held == want:  # with fewer copies, the new one would stay as an extra copy
            missing.append(_Missing(3, d.priority, 0, name, "replaces a copy of an old version"))
        if two_machines and group.held >= want and len(group.machines) == 1:
            # All copies went to one machine while the others were full. Low load removes the extra copy later.
            missing.append(_Missing(0, d.priority, 0, name, "all copies on one machine", new_machine=True))
    starts, no_room = _place(company, deployments, bounds, fleet, sorted(missing))
    # Repairs free devices, starts serve users, drained copies can wait.
    return Plan([*changes, *repairs, *starts, *drained], no_room)


def _judged(copy: Copy, company: Company, deployments: Mapping[str, ManagedDeployment]) -> Copy:
    """A copy on other devices than its record asks for is an old version too: the tier has changed."""
    d = deployments.get(copy.deployment)
    has = [company.machines[copy.machine].devices.get(device) for device in copy.devices]
    return replace(copy, current=copy.current and (d is None or has == [d.device_kind] * d.gpus_per_copy))


def plan_for(
    company: Company, deployments: Mapping[str, Deployment], fleet: Fleet, name: str, busy: bool | None
) -> Plan:
    """The next steps of one deployment, from its record alone. The others that run count for the room they need."""
    running = {copy.deployment for copy in fleet.copies}
    own = {n: d for n, d in managed(deployments).items() if n == name or n in running}
    limits = {n: copies.bounds(d, copies.least_copies(d), busy if n == name else None) for n, d in own.items()}
    plan = decide(company, own, limits, {}, fleet)
    return Plan([action for action in plan.actions if action.deployment == name], plan.no_room)


def wanted_copies(company: Company, bound: Bounds, load: Load, held: int) -> int:
    """Up at 70% load, down by one after 30 minutes under 30%. Without metrics, as many as there are.

    `held` counts the copies that start or drain too. So a copy that is ready just after a peak still
    serves, and a draining copy returns to the route when the load does.
    """
    rule, want = company.scaler, held
    needed = 0 if load.now is None else copies.copies_for(load.now, rule.add_at_load)
    if needed > held:
        want = needed
    elif load.now is not None and load.highest is not None and load.highest < rule.remove_below_load * held:
        want = held - 1
    return min(max(want, bound.floor), bound.ceiling)


@dataclass
class _Copies:
    """One deployment's copies by role."""

    serving: list[Copy] = field(default_factory=list)  # ready and in the route
    waiting: list[Copy] = field(default_factory=list)  # ready, not in the route: new, or draining
    starting: list[Copy] = field(default_factory=list)
    failed: list[Copy] = field(default_factory=list)
    unsure: list[tuple[str, str]] = field(default_factory=list)  # listed: machine that does not answer now, URL
    away_urls: list[str] = field(default_factory=list)  # on a failed machine, but Traefik still reaches them
    foreign_urls: list[str] = field(default_factory=list)  # listed, but no copy that `tgs` started

    @property
    def running(self) -> int:
        return len(self.serving) + len(self.unsure)

    @property
    def held(self) -> int:
        return self.running + len(self.waiting) + len(self.starting)

    @property
    def replacements(self) -> int:
        """While a new version rolls out, one copy more than wanted: the new one before, the old one after the swap."""
        old = [c for c in [*self.serving, *self.waiting] if not c.current]
        new = [c for c in [*self.starting, *self.waiting] if c.current]
        return int(bool(old) and (bool(new) or any(not c.current for c in self.waiting)))

    @property
    def machines_serving(self) -> set[str]:
        return {c.machine for c in self.serving} | {machine for machine, _ in self.unsure}

    @property
    def machines(self) -> set[str]:
        return self.machines_serving | {c.machine for c in [*self.waiting, *self.starting]}

    @staticmethod
    def of(name: str, fleet: Fleet, company: Company) -> _Copies:
        group = _Copies()
        listed = {url for routes in fleet.routes if routes and name in routes for url in routes[name].urls}
        for copy in sorted(fleet.copies, key=lambda c: (not c.current, c.machine, c.devices)):
            if copy.deployment != name:
                continue
            if copy.state == "failed":
                group.failed.append(copy)
            elif copy.state == "ready" and copy.url in listed:
                group.serving.append(copy)
            elif copy.state == "ready" and copy.in_progress is not None:
                group.waiting.append(copy)
            else:
                group.starting.append(copy)
        machine_at = {machine.address: machine_name for machine_name, machine in company.machines.items()}
        for url in sorted(listed - {copy.url for copy in fleet.copies}):  # another deployment may have its port now
            machine = machine_at.get(urlsplit(url).hostname or "")
            if machine in fleet.unsure:
                group.unsure.append((machine, url))
            elif machine in fleet.failed:
                # A dead one must go: with each change of the route, Traefik sends to all entries until its next check.
                if url in fleet.reached:
                    group.away_urls.append(url)
            else:
                group.foreign_urls.append(url)
        return group


def _copy_to_remove(deployment: ManagedDeployment, serving: list[Copy], added: list[Copy]) -> Copy | None:
    """An old version first, then the copy with the fewest requests. Not one that leaves a no-outage deployment on a
    single machine. Only the last old copy may do that: its GPU then takes the copy that goes to the second machine."""

    def allowed(copy: Copy) -> bool:
        left = {c.machine for c in [*serving, *added] if c is not copy}
        return copies.least_copies(deployment) == 1 or len(left) >= min(2, len({c.machine for c in serving}))

    known = [c for c in serving if c.in_progress is not None]
    candidates = [c for c in known if allowed(c)]
    if any(not c.current for c in serving):
        candidates = [c for c in candidates if not c.current] or [c for c in known if not c.current]
    return min(candidates, key=lambda c: c.in_progress, default=None)


def _route(
    deployment: ManagedDeployment, group: _Copies, added: list[Copy], removed: Copy | None, want: int, reason: str
) -> SetRoute:
    urls = [c.url for c in [*group.serving, *added] if c is not removed]
    urls += [url for _, url in group.unsure] + group.away_urls
    if len(urls) < want:
        urls += group.foreign_urls  # copies started by hand serve until those of `tgs` do
    limit = max(1, len(urls)) * deployment.capacity.concurrent
    # Without any copy the route is empty, because the port of a failed copy may go to another deployment. Then a
    # sleeping copy answers, or clients get 503.
    return SetRoute(deployment.name, tuple(sorted(urls)), limit, reason)


def _differs(route: SetRoute, sleeping: bool, fleet: Fleet) -> bool:
    wanted, none = (Route(frozenset(urls), route.limit, sleeping) for urls in (route.urls, ()))
    return any(routes is not None and routes.get(route.deployment, none) != wanted for routes in fleet.routes)


def _why(load: Load, want: int, bound: Bounds) -> str:
    demand = "unknown" if load.now is None else f"{load.now:.2f}"
    highest = "unknown" if load.highest is None else f"{load.highest:.2f}"
    return f"demand {demand} copies, highest {highest}, at least {bound.floor}, at most {bound.ceiling}, wants {want}"


# --- Placement --------------------------------------------------------------


def _place(
    company: Company,
    deployments: Mapping[str, ManagedDeployment],
    bounds: Mapping[str, Bounds],
    fleet: Fleet,
    missing: list[_Missing],
) -> tuple[list[Start], Counter[str]]:
    starts: list[Start] = []
    no_room: Counter[str] = Counter()
    doubtful = fleet.doubtful
    free = {
        (machine, kind): sorted(devices, key=lambda device, m=machine: (m, device) in doubtful)
        for (machine, kind), devices in fleet.free.items()
    }
    answering = {machine for machine, _ in free}
    placed = Counter((c.deployment, c.machine) for c in fleet.copies if c.state != "failed")
    # A replacement goes to a machine without a copy of the new version, so that the old copy there can leave.
    stays = Counter((c.deployment, c.machine) for c in fleet.copies if c.state != "failed" and c.current)

    def keeps_headroom(deployment: ManagedDeployment, machine: str) -> bool:
        """With one more copy there, does every covered floor survive the failure of any machine?"""
        left = {place: len(devices) for place, devices in free.items()}
        left[machine, deployment.device_kind] -= deployment.gpus_per_copy
        then = placed + Counter([(deployment.name, machine)])
        needs: dict[str, list[copies.Need]] = {failed: [] for failed in answering}
        for name, d in deployments.items():
            if not copies.covered(company, d):
                continue
            on = {m: then[name, m] for m in company.machines}
            for failed in answering:
                lost = copies.lost_floor_copies(on, failed, bounds[name].floor)
                needs[failed] += [copies.Need(d.device_kind, d.gpus_per_copy)] * lost
        return copies.survives_any_failure(needs, left)

    for need in missing:
        d = deployments[need.deployment]
        kind, count = d.device_kind, d.gpus_per_copy
        machines = [m for m in answering if len(free.get((m, kind), ())) >= count]
        if need.new_machine:
            machines = [m for m in machines if not placed[d.name, m]]
        if need.rank in (1, 2, 4):  # covered floors may use the headroom, and an update borrows it for some minutes
            machines = [m for m in machines if keeps_headroom(d, m)]
        if not machines:
            no_room[d.name] += 1
            continue

        # Devices that worked before, then different machines for one deployment's copies, then the fullest machine.
        def preference(m: str, name: str = d.name, kind: str = kind, count: int = count) -> tuple:
            devices = free[m, kind]
            doubts = sum((m, device) in doubtful for device in devices[:count])
            return doubts, stays[name, m], placed[name, m], len(devices), m

        machine = min(machines, key=preference)
        starts.append(Start(d.name, machine, tuple(free[machine, kind][:count]), need.reason))
        del free[machine, kind][:count]
        placed[d.name, machine] += 1
        stays[d.name, machine] += 1
    return starts, no_room
