"""What the scaler does this minute, as a pure function of what it sees."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from .. import rules
from ..settings import Company, ScaledDeployment

LATEST_MINUTES = 3  # an older last value counts as missing


# --- What the scaler sees ---------------------------------------------------


@dataclass(frozen=True)
class Copy:
    deployment: str
    machine: str
    gpus: tuple[int, ...]  # the first one identifies the copy on its machine
    url: str
    state: Literal["ready", "starting", "failed"]
    in_progress: float | None = None  # requests inside it; None: it did not answer this minute
    current: bool = True  # False: its compose file has changed since it started


@dataclass(frozen=True)
class Route:
    """The copy list of one deployment, as one Traefik instance has it."""

    urls: frozenset[str]
    limit: int | None  # requests in progress


@dataclass(frozen=True)
class Fleet:
    copies: tuple[Copy, ...]  # on the machines that answer
    free_gpus: Mapping[str, tuple[int, ...]]  # per machine that answers: its unused scaler_gpus
    unsure: frozenset[str]  # machines that missed a check, but not enough of them to count as failed
    failed: frozenset[str]  # machines that missed enough of them
    routes: tuple[Mapping[str, Route] | None, ...]  # per Traefik instance; None: it did not answer
    reached: frozenset[str] = frozenset()  # listed URLs whose health check in Traefik is good
    doubtful_gpus: frozenset[tuple[str, int]] = frozenset()  # machine and GPU where a copy did not start


@dataclass(frozen=True)
class Load:
    """Demand in copies' worth of work. None: the metrics are missing or old."""

    now: float | None = None
    highest: float | None = None  # of the last remove_after_minutes

    @staticmethod
    def of(window: Sequence[float]) -> Load:
        """The load at the end of a window of demands. A gap in the window blocks a removal, not an addition."""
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
    gpus: tuple[int, ...]
    reason: str


@dataclass(frozen=True)
class Stop:
    deployment: str
    machine: str
    gpu: int  # the copy's first one
    reason: str


Action = SetRoute | Start | Stop


@dataclass(frozen=True)
class Plan:
    actions: list[Action]
    no_room: Counter[str]  # deployment → copies it needs and cannot get


# --- The decision -----------------------------------------------------------


@dataclass(frozen=True, order=True)
class _Missing:
    """One copy to start. The order of the fields is the order in which missing copies are placed."""

    rank: int  # 0: covered floor, 1: other floor, 2: above the floor, 3: replaces an old version
    priority: int
    above_floor: int
    deployment: str
    reason: str = field(compare=False)
    new_machine: bool = field(default=False, compare=False)  # only where the deployment has no copy


def decide(
    company: Company,
    deployments: Mapping[str, ScaledDeployment],
    floors: Mapping[str, int],
    loads: Mapping[str, Load],
    fleet: Fleet,
) -> Plan:
    changes: list[Action] = []
    repairs: list[Action] = []
    drained: list[Action] = []
    missing: list[_Missing] = []
    for name, deployment in deployments.items():
        load, floor = loads.get(name, Load()), floors[name]
        group = _Copies.of(name, fleet, company)
        want = wanted_copies(company, deployment, floor, load, group.held - group.replacements)
        # The best copy to add is of the current version, on a machine where no other copy serves.
        ready = sorted(group.waiting, key=lambda c: (not c.current, c.machine in group.machines_serving))
        added = ready[: max(0, want - group.running)]
        rolls_out = any(not c.current for c in group.serving)
        if rolls_out and not added:
            added = [c for c in group.waiting if c.current][:1]
        if not added and not deployment.outage_accepted and len(group.machines_serving) == 1:
            added = [c for c in group.waiting if c.current and c.machine not in group.machines_serving][:1]
        removed = None
        if group.running + (len(added) if rolls_out else 0) > want:
            removed = _copy_to_remove(deployment, group.serving, added)
        reason = _why(load, want, floor)
        route = _route(deployment, group, added, removed, want, reason)
        if _differs(route, fleet):
            changes.append(route)

        repairs += [Stop(name, c.machine, c.gpus[0], "failed its checks") for c in group.failed]
        if load.now is not None and None not in fleet.routes:
            surplus = [c for c in group.waiting if c not in added and c.in_progress == 0]
            drained += [Stop(name, c.machine, c.gpus[0], "left the copy list, no requests") for c in surplus]
        floor_rank = 0 if rules.covered(company, deployment) else 1
        for count in range(group.held + 1, want + 1):
            above = max(0, count - floor)
            missing.append(_Missing(2 if above else floor_rank, deployment.priority, above, name, reason))
        if rolls_out and group.held == want:  # with fewer copies, the new one would stay as an extra copy
            missing.append(_Missing(3, deployment.priority, 0, name, "replaces a copy of an old version"))
        if not deployment.outage_accepted and group.held >= want and len(group.machines) == 1:
            # All copies went to one machine while the others were full. Low load removes the extra copy later.
            missing.append(_Missing(0, deployment.priority, 0, name, "all copies on one machine", new_machine=True))
    starts, no_room = _place(company, deployments, floors, fleet, sorted(missing))
    # Repairs free GPUs, starts serve users, drained copies can wait a minute.
    return Plan([*changes, *[*repairs, *starts, *drained][: company.scaler.actions_per_minute]], no_room)


def wanted_copies(company: Company, deployment: ScaledDeployment, floor: int, load: Load, held: int) -> int:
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
    unsure: list[tuple[str, str]] = field(default_factory=list)  # listed: machine that missed a check, URL
    away_urls: list[str] = field(default_factory=list)  # on a failed machine, but Traefik still reaches them
    foreign_urls: list[str] = field(default_factory=list)  # listed, but no copy that the scaler knows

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
        for copy in sorted(fleet.copies, key=lambda c: (not c.current, c.machine, c.gpus)):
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
        for url in sorted(listed - {copy.url for copy in fleet.copies if copy.deployment == name}):
            machine = machine_at.get(urlsplit(url).hostname or "")
            if machine in fleet.unsure:
                group.unsure.append((machine, url))
            elif machine in fleet.failed:
                # A dead one must go: with each change of the list, Traefik sends to all entries until its next check.
                if url in fleet.reached:
                    group.away_urls.append(url)
            else:
                group.foreign_urls.append(url)
        return group


def _copy_to_remove(deployment: ScaledDeployment, serving: list[Copy], added: list[Copy]) -> Copy | None:
    """An old version first, then the copy with the fewest requests. Not one that leaves a no-outage deployment on a
    single machine. Only the last old copy may do that: its GPU then takes the copy that goes to the second machine."""

    def allowed(copy: Copy) -> bool:
        left = {c.machine for c in [*serving, *added] if c is not copy}
        return deployment.outage_accepted or len(left) >= min(2, len({c.machine for c in serving}))

    known = [c for c in serving if c.in_progress is not None]
    candidates = [c for c in known if allowed(c)]
    if any(not c.current for c in serving):
        candidates = [c for c in candidates if not c.current] or [c for c in known if not c.current]
    return min(candidates, key=lambda c: c.in_progress, default=None)


def _route(
    deployment: ScaledDeployment, group: _Copies, added: list[Copy], removed: Copy | None, want: int, reason: str
) -> SetRoute:
    urls = [c.url for c in [*group.serving, *added] if c is not removed]
    urls += [url for _, url in group.unsure] + group.away_urls
    if len(urls) < want:
        urls += group.foreign_urls  # copies started by hand serve until the scaler's own ones do
    limit = max(1, len(urls)) * deployment.capacity.concurrent
    # Without any copy the list is empty, and clients get 503: the port of a failed copy may go to another deployment.
    return SetRoute(deployment.name, tuple(sorted(urls)), limit, reason)


def _differs(route: SetRoute, fleet: Fleet) -> bool:
    wanted, none = Route(frozenset(route.urls), route.limit), Route(frozenset(), route.limit)
    return any(routes is not None and routes.get(route.deployment, none) != wanted for routes in fleet.routes)


def _why(load: Load, want: int, floor: int) -> str:
    demand = "unknown" if load.now is None else f"{load.now:.2f}"
    highest = "unknown" if load.highest is None else f"{load.highest:.2f}"
    return f"demand {demand} copies, highest {highest}, floor {floor}, wants {want}"


# --- Placement --------------------------------------------------------------


def _place(
    company: Company,
    deployments: Mapping[str, ScaledDeployment],
    floors: Mapping[str, int],
    fleet: Fleet,
    missing: list[_Missing],
) -> tuple[list[Start], Counter[str]]:
    starts: list[Start] = []
    no_room: Counter[str] = Counter()
    doubtful = fleet.doubtful_gpus
    free = {m: sorted(gpus, key=lambda gpu, m=m: (m, gpu) in doubtful) for m, gpus in fleet.free_gpus.items()}
    gpu_types = {name: machine.gpu_type for name, machine in company.machines.items()}
    placed = Counter((c.deployment, c.machine) for c in fleet.copies if c.state != "failed")
    # A replacement goes to a machine without a copy of the new version, so that the old copy there can leave.
    stays = Counter((c.deployment, c.machine) for c in fleet.copies if c.state != "failed" and c.current)

    def keeps_headroom(deployment: ScaledDeployment, machine: str) -> bool:
        """With one more copy there, does every covered floor survive the failure of any machine?"""
        left = {m: len(gpus) - (deployment.gpus_per_copy if m == machine else 0) for m, gpus in free.items()}
        then = placed + Counter([(deployment.name, machine)])
        needs: dict[str, list[rules.Need]] = {failed: [] for failed in free}
        for name, d in deployments.items():
            if not rules.covered(company, d):
                continue
            on = {m: then[name, m] for m in company.machines}
            for failed in free:
                lost = rules.lost_floor_copies(on, failed, floors[name])
                needs[failed] += [rules.Need(d.gpu_type, d.gpus_per_copy)] * lost
        return rules.survives_any_failure(needs, left, gpu_types)

    def doubt(machine: str, gpus: int) -> int:
        return sum((machine, gpu) in doubtful for gpu in free[machine][:gpus])

    for need in missing:
        d = deployments[need.deployment]
        machines = [m for m, gpus in free.items() if gpu_types[m] == d.gpu_type and len(gpus) >= d.gpus_per_copy]
        if need.new_machine:
            machines = [m for m in machines if not placed[d.name, m]]
        if need.rank in (1, 2):  # covered floors may use the headroom, and an update borrows it for some minutes
            machines = [m for m in machines if keeps_headroom(d, m)]
        if not machines:
            no_room[d.name] += 1
            continue

        # GPUs that worked before, then different machines for one deployment's copies, then the fullest machine.
        def preference(m: str, d: ScaledDeployment = d) -> tuple[int, int, int, int, str]:
            return doubt(m, d.gpus_per_copy), stays[d.name, m], placed[d.name, m], len(free[m]), m

        machine = min(machines, key=preference)
        starts.append(Start(d.name, machine, tuple(free[machine][: d.gpus_per_copy]), need.reason))
        del free[machine][: d.gpus_per_copy]
        placed[d.name, machine] += 1
        stays[d.name, machine] += 1
    return starts, no_room
