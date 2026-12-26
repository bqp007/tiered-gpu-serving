"""The next steps from what runs to what should run, as a pure function: for the scaler, `tgs apply` and the replay."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from ..connections import routes
from ..fleet import Action, Copy, Fleet, SetRoute, Stop
from ..settings import Company, Deployment, ManagedDeployment, managed
from .copies import Need, least_copies
from .placement import Held, Missing, Rank, covered, place


@dataclass(frozen=True)
class Plan:
    actions: list[Action]
    no_room: Counter[str]  # deployment → copies it needs and cannot get
    needed: Mapping[str, int]  # deployment → copies with devices of their own that its traffic needs
    wanted: Mapping[str, int]  # deployment → these and the spare ones
    leaving: Mapping[Copy, Collection[str]]  # spare copy → the deployments that need its devices
    waits_for: Mapping[str, str]  # deployment → what is not as it should be, and no action here can hurry

    def first(self, count: int) -> list[Action]:
        """All changes of routes, and the first `count` starts and stops."""
        changes = [a for a in self.actions if isinstance(a, SetRoute)]
        return changes + [a for a in self.actions if not isinstance(a, SetRoute)][:count]


def decide(
    company: Company, deployments: Mapping[str, ManagedDeployment], needs: Mapping[str, Need], fleet: Fleet
) -> Plan:
    return _decide(company, deployments, needs, fleet, growing=deployments)


def _decide(
    company: Company,
    deployments: Mapping[str, ManagedDeployment],
    needs: Mapping[str, Need],
    fleet: Fleet,
    growing: Collection[str],
) -> Plan:
    """Only the deployments that are `growing` get the copies that they miss."""
    fleet = replace(fleet, copies=tuple(_judged(copy, company, deployments) for copy in fleet.copies))
    copies = {name: _Copies.of(name, fleet, company) for name in deployments}
    goals = {name: _goal(company, d, needs[name], copies[name], fleet) for name, d in deployments.items()}
    floors = {name: need.floor for name, need in needs.items()}
    missing = [copy for name in growing for copy in _missing(company, deployments[name], goals[name], copies[name])]
    held = {name: has.for_placement(goals[name].needed) for name, has in copies.items()}
    placed = place(company, deployments, floors, fleet, missing, held)
    steps = {n: _steps(company, d, goals[n], copies[n], placed.leaving, fleet) for n, d in deployments.items()}
    actions: list[Action] = [step.route for step in steps.values() if step.route]
    # Repairs free devices, starts serve users, and the rest can wait.
    actions += [stop for step in steps.values() for stop in step.repairs]
    actions += placed.starts
    actions += [stop for step in steps.values() for stop in step.drained]
    actions += placed.spare_starts
    waits_for = {name: step.waits_for for name, step in steps.items()}
    for copy, names in placed.leaving.items():
        for name in sorted(names):
            waits_for[name].append(f"{copy.deployment} gives up {_place(copy)}")
    return Plan(
        actions,
        no_room=placed.no_room,
        needed={name: goal.needed for name, goal in goals.items()},
        wanted={name: goal.wanted for name, goal in goals.items()},
        leaving=placed.leaving,
        waits_for={name: "; ".join(items) for name, items in waits_for.items() if items},
    )


def plan_for(
    company: Company, deployments: Mapping[str, Deployment], needs: Mapping[str, Need], fleet: Fleet, name: str
) -> Plan:
    """The next steps of one deployment, and those of the spare copies that leave for it. The others keep the room that
    they need. An acting scaler also starts what they miss, so both have to come to the same plan."""
    all_of_them = managed(deployments)
    growing = all_of_them if company.scaler.mode == "act" else [name]
    plan = _decide(company, all_of_them, needs, fleet, growing)
    leaving = [copy for copy, to in plan.leaving.items() if name in to]
    routes = {copy.deployment for copy in leaving}
    stops = {(copy.machine, copy.devices[0]) for copy in leaving}

    def is_for_it(action: Action) -> bool:
        if isinstance(action, Stop) and (action.machine, action.device) in stops:
            return True
        return action.deployment == name or isinstance(action, SetRoute) and action.deployment in routes

    return replace(plan, actions=[action for action in plan.actions if is_for_it(action)])


def _judged(copy: Copy, company: Company, deployments: Mapping[str, ManagedDeployment]) -> Copy:
    """A copy on other devices than its record asks for is an old version too: the tier has changed."""
    d = deployments.get(copy.deployment)
    return replace(copy, current=copy.current and (d is None or _has_its_devices(copy, company, d)))


def _has_its_devices(copy: Copy, company: Company, d: ManagedDeployment) -> bool:
    kinds = [company.machines[copy.machine].devices.get(device) for device in copy.devices]
    return kinds == [d.device_kind] * d.gpus_per_copy


# --- One deployment ---------------------------------------------------------


@dataclass
class _Copies:
    """One deployment's copies by role."""

    serving: list[Copy] = field(default_factory=list)  # in the route
    waiting: list[Copy] = field(default_factory=list)  # ready, not in the route: new, or draining
    starting: list[Copy] = field(default_factory=list)  # or silent, and not in the route
    failed: list[Copy] = field(default_factory=list)
    unsure: list[tuple[str, str]] = field(default_factory=list)  # listed: machine that does not answer now, URL
    away: list[tuple[str, str]] = field(default_factory=list)  # on a failed machine, but Traefik still reaches them
    foreign_urls: list[str] = field(default_factory=list)  # listed, but no copy that `tgs` started

    @staticmethod
    def of(name: str, fleet: Fleet, company: Company) -> _Copies:
        has = _Copies()
        listed = {url for lists in fleet.routes if lists and name in lists for url in lists[name].urls}
        for copy in sorted(fleet.copies, key=lambda c: (not c.current, c.machine, c.devices)):
            if copy.deployment != name:
                continue
            if copy.state == "failed":
                has.failed.append(copy)
            elif copy.state != "starting" and copy.url in listed:
                has.serving.append(copy)
            elif copy.state == "ready":
                has.waiting.append(copy)
            else:
                has.starting.append(copy)
        machine_at = {machine.address.lower(): machine_name for machine_name, machine in company.machines.items()}
        for url in sorted(listed - {copy.url for copy in fleet.copies}):  # another deployment may have its port now
            machine = machine_at.get(urlsplit(url).hostname or "")
            if machine in fleet.unsure:
                has.unsure.append((machine, url))
            elif machine in fleet.failed:
                # A dead one must go: with each change of the route, Traefik sends to all entries until its next check.
                if url in fleet.reached:
                    has.away.append((machine, url))
            else:
                has.foreign_urls.append(url)
        return has

    @property
    def running(self) -> int:
        return len(self.serving) + len(self.unsure)

    @property
    def held(self) -> int:
        return self.running + len(self.waiting) + len(self.starting)

    @property
    def replacements(self) -> int:
        """While a new version rolls out, one copy more than wanted: the new one before, the old one after the swap."""
        return int(bool(self.old_ones) and (bool(self.new_ones) or any(not c.current for c in self.waiting)))

    @property
    def old_ones(self) -> list[Copy]:
        return [c for c in [*self.serving, *self.waiting] if not c.current]

    @property
    def new_ones(self) -> list[Copy]:
        """Of the current version, not in the route yet."""
        return [c for c in [*self.starting, *self.waiting] if c.current]

    @property
    def machines_serving(self) -> set[str]:
        return {c.machine for c in self.serving} | {machine for machine, _ in self.unsure}

    @property
    def machines(self) -> set[str]:
        return self.machines_serving | {c.machine for c in [*self.waiting, *self.starting]}

    def for_placement(self, needed: int) -> Held:
        """Without the silent ones: they neither serve nor leave."""
        serving = [c for c in self.serving if c.in_progress is not None]
        others = [c for c in [*self.waiting, *self.starting] if c.state != "silent"]
        return Held(needed, tuple(serving), tuple(others), updating=bool(self.old_ones))

    def without(self, leaving: Collection[Copy]) -> _Copies:
        lists = {name: getattr(self, name) for name in ("serving", "waiting", "starting")}
        return replace(self, **{name: [c for c in copies if c not in leaving] for name, copies in lists.items()})


@dataclass(frozen=True)
class _Goal:
    """Of one deployment: its number of copies with devices of their own."""

    needed: int  # by its traffic
    wanted: int  # with the spare ones
    in_route: int  # as `wanted`. But the last copy leaves only when a sleeping one can answer
    floor: int
    reason: str


def _goal(company: Company, d: ManagedDeployment, need: Need, has: _Copies, fleet: Fleet) -> _Goal:
    needed = need.needed(company.scaler, _held(company, d, has), has.running)
    wanted = max(needed, need.ceiling) if need.keeps_spares else needed
    last = 1 if has.running and d.name not in fleet.sleeping else 0
    return _Goal(max(last, needed), wanted, max(last, wanted), need.floor, need.why(needed))


@dataclass(frozen=True)
class _Steps:
    """Of one deployment."""

    route: SetRoute | None  # None: every router has it
    repairs: list[Stop]
    drained: list[Stop]
    waits_for: list[str]


def _steps(
    company: Company,
    d: ManagedDeployment,
    goal: _Goal,
    has: _Copies,
    leaving: Mapping[Copy, Collection[str]],
    fleet: Fleet,
) -> _Steps:
    stay = has.without(leaving)
    rolls_out = goal.wanted > 0 and any(not c.current for c in stay.serving)
    added = _copies_to_add(d, stay, goal.in_route, rolls_out)
    too_many = stay.running + (len(added) if rolls_out else 0) > goal.in_route
    removed = _copy_to_remove(d, stay.serving, added) if too_many else None
    going = [c for c in [*has.serving, *has.waiting, *has.starting] if c in leaving]
    reasons = {c: f"{' and '.join(sorted(leaving[c]))} needs its device" for c in going}
    route = _route(d, stay, added, removed, goal.in_route, "; ".join([goal.reason, *reasons.values()]), fleet)
    surplus = [c for c in has.waiting if c not in added]
    empty = [c for c in surplus if c.in_progress == 0 and None not in fleet.routes]
    empty += [c for c in has.starting if c in leaving]
    return _Steps(
        route=route if _differs(company, d, route, fleet) else None,
        repairs=[_stop(c, "failed its checks") for c in has.failed],
        drained=[_stop(c, reasons.get(c, "left the route, no requests")) for c in empty],
        waits_for=_waits_for(d, stay, surplus, goal.wanted, fleet, stuck=too_many and removed is None),
    )


def _held(company: Company, d: ManagedDeployment, has: _Copies) -> int:
    held = has.held - has.replacements
    if d.tier == "sleep_group":  # what an earlier tier left on other devices goes
        copies = [*has.serving, *has.waiting, *has.starting]
        held = min(held, len(has.unsure) + sum(_has_its_devices(c, company, d) for c in copies))
    return held


def _copies_to_add(d: ManagedDeployment, has: _Copies, want: int, rolls_out: bool) -> list[Copy]:
    """To the route: the best are of the current version, on a machine where no other copy serves."""
    ready = sorted(has.waiting, key=lambda c: (not c.current, c.machine in has.machines_serving))
    added = ready[: max(0, want - has.running)]
    if rolls_out and not added:
        added = [c for c in has.waiting if c.current][:1]
    if not added and least_copies(d) == 2 and len(has.machines_serving) == 1:
        added = [c for c in has.waiting if c.current and c.machine not in has.machines_serving][:1]
    return added


def _copy_to_remove(d: ManagedDeployment, serving: list[Copy], added: list[Copy]) -> Copy | None:
    """An old version first, then the copy with the fewest requests. Not one that leaves a no-outage deployment on a
    single machine. Only the last old copy may do that: its GPU then takes the copy that goes to the second machine."""

    def allowed(copy: Copy) -> bool:
        left = {c.machine for c in [*serving, *added] if c is not copy}
        return least_copies(d) == 1 or len(left) >= min(2, len({c.machine for c in serving}))

    known = [c for c in serving if c.in_progress is not None]
    candidates = [c for c in known if allowed(c)]
    if any(not c.current for c in serving):
        candidates = [c for c in candidates if not c.current] or [c for c in known if not c.current]
    return min(candidates, key=lambda c: c.in_progress, default=None)


def _route(
    d: ManagedDeployment, has: _Copies, added: list[Copy], removed: Copy | None, want: int, reason: str, fleet: Fleet
) -> SetRoute:
    urls = [c.url for c in [*has.serving, *added] if c is not removed]
    urls += [url for _, url in [*has.unsure, *has.away]]
    if len(urls) < want or (not urls and d.name not in fleet.sleeping):
        urls += has.foreign_urls  # copies started by hand serve until those of `tgs` do
    # Without any copy the route is empty, because the port of a failed copy may go to another deployment. Then a
    # sleeping copy answers, or clients get 503.
    return SetRoute(d.name, tuple(sorted(urls)), reason)


def _differs(company: Company, d: ManagedDeployment, route: SetRoute, fleet: Fleet) -> bool:
    """From what a router has. A router without this route needs none to no copies."""
    wanted = routes.wanted(company, d, route.urls)
    absent = replace(wanted, urls=frozenset())
    return any(has.get(d.name, absent) != wanted for has in fleet.routes if has is not None)


def _missing(company: Company, d: ManagedDeployment, goal: _Goal, has: _Copies) -> list[Missing]:
    def one(rank: Rank, above_floor: int, reason: str, new_machine: bool = False) -> Missing:
        return Missing(rank, d.priority, above_floor, d.name, reason, new_machine)

    floor_rank = Rank.COVERED_FLOOR if covered(company, d) else Rank.FLOOR
    missing = []
    for count in range(has.held + 1, goal.needed + 1):
        above = max(0, count - goal.floor)
        missing.append(one(Rank.ABOVE_FLOOR if above else floor_rank, above, goal.reason))
    if has.old_ones and goal.wanted and not missing and not has.new_ones and has.held <= goal.in_route:
        # What a deployment of a sleep group holds from an earlier tier gives no right to a GPU.
        no_gpu_yet = d.tier == "sleep_group" and not any(_has_its_devices(c, company, d) for c in has.serving)
        rank, above = (Rank.ABOVE_FLOOR, goal.in_route) if no_gpu_yet else (Rank.NEW_VERSION, 0)
        missing.append(one(rank, above, "replaces a copy of an old version"))
    if least_copies(d) == 2 and has.held >= goal.needed and len(has.machines) == 1:
        # All copies went to one machine while the others were full. An extra copy leaves later.
        missing.append(one(Rank.COVERED_FLOOR, 0, "all copies on one machine", new_machine=True))
    held = has.held + sum(not copy.new_machine for copy in missing)
    for count in range(held + 1, goal.wanted + 1):
        missing.append(one(Rank.SPARE, count - goal.floor, "planned, and a device is free"))
    return missing


def _stop(copy: Copy, reason: str) -> Stop:
    return Stop(copy.deployment, copy.machine, copy.devices[0], reason)


def _place(copy: Copy) -> str:
    return f"the copy on {copy.machine}, device {','.join(copy.devices)}"


def _waits_for(
    d: ManagedDeployment, has: _Copies, surplus: list[Copy], wanted: int, fleet: Fleet, stuck: bool
) -> list[str]:
    """`stuck`: a copy has to leave the route, and none can be chosen."""

    items = [f"{_place(c)}, is not ready yet" for c in has.starting if c.state == "starting"]
    items += [f"{_place(c)}, does not answer" for c in [*has.serving, *has.starting] if c.state == "silent"]
    items += [f"{machine} does not answer" for machine, _ in has.unsure]
    items += [f"{machine} does not answer, but its copy still serves" for machine, _ in has.away]
    if stuck:
        items += [f"{_place(c)}, does not say how many requests it has" for c in has.serving if c.in_progress is None]
    items += [f"{_place(c)}, still has requests" for c in surplus if c.in_progress]
    if None in fleet.routes:
        items.append("a router does not answer, so the old copies stay")
    if wanted == 0 and d.name not in fleet.sleeping:
        items.append(f"no sleeping copy of {d.name} can answer yet")
    return items
