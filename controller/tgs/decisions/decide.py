"""The next steps from what runs to what should run, as a pure function: for the scaler, `tgs apply` and the replay."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from ..connections import routes
from ..fleet import Action, Copy, Fleet, SetRoute, Stop
from ..settings import Company, Deployment, ManagedDeployment, managed
from .copies import Need, Past, least_copies, need_of
from .placement import Missing, Rank, covered, place


@dataclass(frozen=True)
class Plan:
    actions: list[Action]
    no_room: Counter[str]  # deployment → copies it needs and cannot get
    wanted: Mapping[str, int]  # deployment → copies with devices of their own that it should have
    waits_for: Mapping[str, str]  # deployment → what is not as it should be, and no action here can hurry

    def first(self, count: int) -> list[Action]:
        """All changes of routes, and the first `count` starts and stops."""
        changes = [a for a in self.actions if isinstance(a, SetRoute)]
        return changes + [a for a in self.actions if not isinstance(a, SetRoute)][:count]


def decide(
    company: Company, deployments: Mapping[str, ManagedDeployment], needs: Mapping[str, Need], fleet: Fleet
) -> Plan:
    fleet = replace(fleet, copies=tuple(_judged(copy, company, deployments) for copy in fleet.copies))
    steps = {name: _steps(company, d, needs[name], fleet) for name, d in deployments.items()}
    floors = {name: need.floor for name, need in needs.items()}
    missing = [copy for step in steps.values() for copy in step.missing]
    starts, no_room = place(company, deployments, floors, fleet, missing)
    actions: list[Action] = [step.route for step in steps.values() if step.route]
    # Repairs free devices, starts serve users, drained copies can wait.
    actions += [stop for step in steps.values() for stop in step.repairs]
    actions += starts
    actions += [stop for step in steps.values() for stop in step.drained]
    waits_for = {name: "; ".join(step.waits_for) for name, step in steps.items() if step.waits_for}
    return Plan(actions, no_room, {name: step.wanted for name, step in steps.items()}, waits_for)


def plan_for(company: Company, deployments: Mapping[str, Deployment], fleet: Fleet, name: str) -> Plan:
    """The next steps of one deployment, from its record alone. The others that run count for the room they need.

    Its traffic is not known here. So with `copies: auto` it keeps the copies it has, between its limits. Without any,
    it starts with all planned copies, except in a sleep group: there, its sleeping copies answer.
    """
    running = {copy.deployment for copy in fleet.copies}
    own = {n: d for n, d in managed(deployments).items() if n == name or n in running}
    needs = {n: need_of(company, d, Past(is_new=n not in running and d.tier != "sleep_group")) for n, d in own.items()}
    plan = decide(company, own, needs, fleet)
    return replace(plan, actions=[action for action in plan.actions if action.deployment == name])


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
        old = [c for c in [*self.serving, *self.waiting] if not c.current]
        new = [c for c in [*self.starting, *self.waiting] if c.current]
        return int(bool(old) and (bool(new) or any(not c.current for c in self.waiting)))

    @property
    def machines_serving(self) -> set[str]:
        return {c.machine for c in self.serving} | {machine for machine, _ in self.unsure}

    @property
    def machines(self) -> set[str]:
        return self.machines_serving | {c.machine for c in [*self.waiting, *self.starting]}


@dataclass(frozen=True)
class _Steps:
    """Of one deployment."""

    wanted: int
    route: SetRoute | None  # None: every router has it
    repairs: list[Stop]
    missing: list[Missing]
    drained: list[Stop]
    waits_for: list[str]


def _steps(company: Company, d: ManagedDeployment, need: Need, fleet: Fleet) -> _Steps:
    has = _Copies.of(d.name, fleet, company)
    wanted = need.wanted(company.scaler, _held(company, d, has), has.running)
    want = wanted
    if has.running and d.name not in fleet.sleeping:
        want = max(1, wanted)  # the last copy leaves only when a sleeping one can answer
    rolls_out = wanted > 0 and any(not c.current for c in has.serving)
    added = _copies_to_add(d, has, want, rolls_out)
    too_many = has.running + (len(added) if rolls_out else 0) > want
    removed = _copy_to_remove(d, has.serving, added) if too_many else None
    reason = need.why(want)
    route = _route(d, has, added, removed, want, reason, fleet)
    surplus = [c for c in has.waiting if c not in added]
    drained = [c for c in surplus if c.in_progress == 0 and None not in fleet.routes]
    return _Steps(
        wanted=wanted,
        route=route if _differs(company, d, route, fleet) else None,
        repairs=[_stop(c, "failed its checks") for c in has.failed],
        missing=_missing(company, d, need, has, want, rolls_out, reason),
        drained=[_stop(c, "left the route, no requests") for c in drained],
        waits_for=_waits_for(d, has, surplus, wanted, fleet, stuck=too_many and removed is None),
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


def _missing(
    company: Company, d: ManagedDeployment, need: Need, has: _Copies, want: int, rolls_out: bool, reason: str
) -> list[Missing]:
    floor_rank = Rank.COVERED_FLOOR if covered(company, d) else Rank.FLOOR
    missing = []
    for count in range(has.held + 1, want + 1):
        above = max(0, count - need.floor)
        missing.append(Missing(Rank.ABOVE_FLOOR if above else floor_rank, d.priority, above, d.name, reason))
    if rolls_out and has.held == want:  # with fewer copies, the new one would stay as an extra copy
        # What a deployment of a sleep group holds from an earlier tier gives no right to a GPU.
        no_gpu_yet = d.tier == "sleep_group" and not any(_has_its_devices(c, company, d) for c in has.serving)
        rank, above = (Rank.ABOVE_FLOOR, want) if no_gpu_yet else (Rank.NEW_VERSION, 0)
        missing.append(Missing(rank, d.priority, above, d.name, "replaces a copy of an old version"))
    if least_copies(d) == 2 and has.held >= want and len(has.machines) == 1:
        # All copies went to one machine while the others were full. Low load removes the extra copy later.
        why = "all copies on one machine"
        missing.append(Missing(Rank.COVERED_FLOOR, d.priority, 0, d.name, why, new_machine=True))
    return missing


def _stop(copy: Copy, reason: str) -> Stop:
    return Stop(copy.deployment, copy.machine, copy.devices[0], reason)


def _waits_for(
    d: ManagedDeployment, has: _Copies, surplus: list[Copy], wanted: int, fleet: Fleet, stuck: bool
) -> list[str]:
    """`stuck`: a copy has to leave the route, and none can be chosen."""

    def on(copy: Copy) -> str:
        return f"the copy on {copy.machine}, device {','.join(copy.devices)},"

    items = [f"{on(c)} is not ready yet" for c in has.starting if c.state == "starting"]
    items += [f"{on(c)} does not answer" for c in [*has.serving, *has.starting] if c.state == "silent"]
    items += [f"{machine} does not answer" for machine, _ in has.unsure]
    items += [f"{machine} does not answer, but its copy still serves" for machine, _ in has.away]
    if stuck:
        items += [f"{on(c)} does not say how many requests it has" for c in has.serving if c.in_progress is None]
    items += [f"{on(c)} still has requests" for c in surplus if c.in_progress]
    if None in fleet.routes:
        items.append("a router does not answer, so the old copies stay")
    if wanted == 0 and d.name not in fleet.sleeping:
        items.append(f"no sleeping copy of {d.name} can answer yet")
    return items
