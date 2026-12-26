"""Which devices the missing copies get: free ones, then those of spare copies. The floors that count keep room for the
loss of any one machine: free devices, and those of spare copies."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum

from ..fleet import Copy, Fleet, Start
from ..settings import Company, Deployment, ManagedDeployment
from .copies import least_copies


class Rank(IntEnum):
    """The order in which missing copies get devices."""

    COVERED_FLOOR = 0
    FLOOR = 1
    ABOVE_FLOOR = 2
    NEW_VERSION = 3  # replaces a copy of an old one
    SPARE = 4  # planned, but the traffic does not need it


@dataclass(frozen=True, order=True)
class Missing:
    """One copy to start. The fields are in the order of their weight."""

    rank: Rank
    priority: int
    above_floor: int  # 1 for the first copy above the floor, 2 for the next one
    deployment: str
    reason: str = field(compare=False)
    new_machine: bool = field(default=False, compare=False)  # only where the deployment has no copy


@dataclass(frozen=True)
class Held:
    """The copies of one deployment that answer or start. Those above `needed` are spare."""

    needed: int
    serving: tuple[Copy, ...]  # in the route
    others: tuple[Copy, ...]
    updating: bool  # some are of an old version


@dataclass(frozen=True)
class Placed:
    starts: list[Start]
    spare_starts: list[Start]  # they can wait
    leaving: dict[Copy, set[str]]  # spare copy → the deployments that need its devices
    no_room: Counter[str]  # deployment → copies that it needs and cannot get


def covered(company: Company, d: Deployment) -> bool:
    """Its floor has headroom: when a machine fails, there is room for its lost copies on the others. In a sleep group,
    the second copy covers a failure."""
    return d.tier != "sleep_group" and (company.scaler.headroom_scope == "all" or d.outage_accepted is False)


def place(
    company: Company,
    deployments: Mapping[str, ManagedDeployment],
    floors: Mapping[str, int],
    fleet: Fleet,
    missing: Iterable[Missing],
    held: Mapping[str, Held],
) -> Placed:
    """A copy starts at once on free devices, if the headroom stays. Else, for a copy that is needed, spare copies
    leave, and it starts after them."""
    devices = _Devices(company, deployments, floors, fleet, held)
    placed = Placed([], [], {}, Counter())
    for copy in sorted(missing):
        found = devices.take(copy)
        if isinstance(found, Start):
            (placed.spare_starts if copy.rank == Rank.SPARE else placed.starts).append(found)
        elif not found and copy.rank != Rank.SPARE:
            placed.no_room[copy.deployment] += 1
        else:
            for spare in found:
                placed.leaving.setdefault(spare, set()).add(copy.deployment)
    return placed


class _Devices:
    """The free devices, the spare copies, and where each deployment has its copies."""

    def __init__(
        self,
        company: Company,
        deployments: Mapping[str, ManagedDeployment],
        floors: Mapping[str, int],
        fleet: Fleet,
        held: Mapping[str, Held],
    ):
        self._deployments, self._held, self._doubtful = deployments, held, fleet.doubtful
        self._kinds = {name: machine.devices for name, machine in company.machines.items()}
        self._by_ease = sorted((copy for has in held.values() for copy in has.serving + has.others), key=self._ease)
        self._leaving: dict[Copy, int] = {}  # and its devices that no other copy waits for yet
        self._free = {
            (machine, kind): sorted(devices, key=lambda device, m=machine: (m, device) in fleet.doubtful)
            for (machine, kind), devices in fleet.free.items()
        }
        self._answering = {machine for machine, _ in self._free}
        self._unsure = {kind for machine in fleet.unsure for kind in self._kinds[machine].values()}
        self._covered_floors = Counter({name: floors[name] for name, d in deployments.items() if covered(company, d)})
        self._needed = {name: has.needed for name, has in held.items()}
        # Those on the devices that their records ask for. The others go when the change of tier is done.
        good = [
            copy
            for copy in fleet.copies
            if copy.state != "failed"
            and copy.deployment in deployments
            and self._kind(copy) == deployments[copy.deployment].device_kind
        ]
        self._copies = Counter((copy.deployment, copy.machine) for copy in good)
        self._new_copies = Counter((copy.deployment, copy.machine) for copy in good if copy.current)

    def take(self, copy: Missing) -> Start | list[Copy]:
        """When too few devices are free, or the headroom would be lost: the spare copies that have to leave first. An
        empty list: no room."""
        d = self._deployments[copy.deployment]
        going = [spare for spare in self._leaving if self._kind(spare) == d.device_kind]
        if copy.rank == Rank.NEW_VERSION and going:
            # It waits for them too. Else it and the deployment that grows would take devices from each other in turns.
            return going
        for spares, doubtful in self._offers(copy):
            ways = {machine: self._must_leave(copy, d, machine, spares, doubtful) for machine in self._answering}
            machines = [machine for machine, leaving in ways.items() if leaving is not None]
            if machines:
                machine = min(machines, key=lambda m: self._preference(d, m, ways[m]))
                return self._use(copy, d, machine, ways[machine], doubtful)
        return []

    def _offers(self, copy: Missing) -> list[tuple[list[Copy], bool]]:
        """The spare copies that may leave for it, and whether it may use devices on which a copy did not start. The
        first offer with room counts."""
        if copy.rank == Rank.SPARE:
            return [([], True)]
        if copy.rank == Rank.NEW_VERSION:  # which may be why it did not start, so it takes no second spare copy
            its_old_ones = [c for c in self._by_ease if c.deployment == copy.deployment and not c.current]
            # Two updates that take copies from each other would never end.
            others = [c for c in self._by_ease if not self._held[c.deployment].updating]
            return [([], True), (its_old_ones, True), (others, True)]
        return [([], False), (self._by_ease, False), (self._by_ease, True)]

    def _must_leave(
        self, copy: Missing, d: ManagedDeployment, machine: str, spares: list[Copy], doubtful: bool
    ) -> list[Copy] | None:
        """The fewest found that make room for the copy. One there gives its devices, and one on any machine can give
        back headroom. None: the copy cannot go to this machine."""

        def is_enough(leaving: list[Copy]) -> bool:
            return self._may_use(copy, d, machine, leaving, doubtful)

        there = [c for c in spares if self._kind(c) == d.device_kind and c.machine == machine]
        elsewhere = [c for c in spares if self._kind(c) == d.device_kind and c.machine != machine]
        found = []
        for order in (there + elsewhere, elsewhere + there):
            leaving: list[Copy] = []
            for spare in order:
                if not is_enough(leaving) and self._may_leave(spare, {*self._leaving, *leaving}):
                    leaving.append(spare)
            if is_enough(leaving):
                for spare in reversed(leaving):
                    others = [c for c in leaving if c != spare]
                    leaving = others if is_enough(others) else leaving
                found.append(leaving)
        return min(found, key=len, default=None)

    def _may_leave(self, copy: Copy, gone: set[Copy]) -> bool:
        """Without it and those `gone`, its deployment has what it needs. For a copy in the route, only the others there
        count. When no outage is accepted, they stay on two machines. Only the last old copy may leave its machine: the
        next copy goes there."""
        has = self._held[copy.deployment]
        before = {*has.serving, *(() if copy in has.serving else has.others)} - gone
        left = before - {copy}
        if copy not in before or len(left) < has.needed:
            return False
        last_old = not copy.current and all(c.current for c in {*has.serving, *has.others} - {copy})
        if least_copies(self._deployments[copy.deployment]) == 1 or last_old:
            return True
        return len({c.machine for c in left}) >= min(2, len({c.machine for c in before}))

    def _may_use(self, copy: Missing, d: ManagedDeployment, machine: str, leaving: list[Copy], doubtful: bool) -> bool:
        """When these copies have left: enough devices, and the rules of its rank."""
        devices = len(self._usable(d, machine, doubtful))
        devices += sum(len(spare.devices) for spare in leaving if spare.machine == machine)
        devices += sum(self._leaving[spare] for spare in self._left_over(d, machine))
        if devices < d.gpus_per_copy or copy.new_machine and self._copies[d.name, machine]:
            return False
        # Covered floors may use the headroom, and an update borrows it for some minutes.
        return copy.rank in (Rank.COVERED_FLOOR, Rank.NEW_VERSION) or self._keeps_headroom(d, machine, leaving)

    def _use(
        self, copy: Missing, d: ManagedDeployment, machine: str, leaving: list[Copy], doubtful: bool
    ) -> Start | list[Copy]:
        """A start on free devices, or the copies that it waits for."""
        taken = tuple(self._usable(d, machine, doubtful)[: d.gpus_per_copy])
        free = self._free.get((machine, d.device_kind), [])
        free[:] = [device for device in free if device not in taken]
        self._leaving |= {spare: len(spare.devices) for spare in leaving}
        waits_for, more = dict.fromkeys(leaving), d.gpus_per_copy - len(taken)
        for spare in self._left_over(d, machine):
            if more:
                used = min(more, self._leaving[spare])
                self._leaving[spare] -= used
                more -= used
                waits_for[spare] = None
        self._copies -= Counter((spare.deployment, spare.machine) for spare in leaving)
        self._copies[d.name, machine] += 1
        self._new_copies[d.name, machine] += 1
        return list(waits_for) or Start(d.name, machine, taken, copy.reason)

    def _kind(self, copy: Copy) -> str | None:
        return self._kinds[copy.machine].get(copy.devices[0])

    def _usable(self, d: ManagedDeployment, machine: str, doubtful: bool) -> list[str]:
        """Free devices of its kind. Those on which a copy did not start come last, or not at all."""
        free = self._free.get((machine, d.device_kind), [])
        return [device for device in free if doubtful or (machine, device) not in self._doubtful]

    def _left_over(self, d: ManagedDeployment, machine: str) -> list[Copy]:
        """The copies that leave there, and give up more devices of its kind than others wait for."""
        return [
            c for c, left in self._leaving.items() if left and c.machine == machine and self._kind(c) == d.device_kind
        ]

    def _doubts(self, d: ManagedDeployment, machine: str) -> int:
        """Among the free devices that it would get, those on which a copy did not start."""
        return sum((machine, device) in self._doubtful for device in self._usable(d, machine, True)[: d.gpus_per_copy])

    def _ease(self, copy: Copy) -> tuple:
        """The first to leave: a copy outside the route, then one of the least important deployment, then the one with
        the fewest requests."""
        in_route, priority = copy in self._held[copy.deployment].serving, self._deployments[copy.deployment].priority
        return in_route, -priority, copy.in_progress or 0, copy.deployment, copy.machine, copy.devices

    def _preference(self, d: ManagedDeployment, machine: str, leaving: list[Copy]) -> tuple:
        """Devices that worked before, then different machines for one deployment's copies, then the fewest spare copies
        to wait for, then those that leave most easily, then the fullest machine.

        The fewest first, so that each one that leaves brings the start nearer. Else the copy could wait here and there
        in turns, while the spare ones start again on the other machine.

        A replacement goes to a machine without a copy of the new version, so that the old copy there can leave.
        """
        copies = self._new_copies[d.name, machine], self._copies[d.name, machine]
        ease = [self._ease(spare) for spare in leaving]
        return self._doubts(d, machine), *copies, len(leaving), ease, len(self._usable(d, machine, True)), machine

    def _keeps_headroom(self, d: ManagedDeployment, machine: str, leaving: list[Copy]) -> bool:
        """With one more copy there, is there headroom for the loss of each machine? Without it the copy may start only
        when there would be none either if nothing but the covered floors ran, as on the last machine."""
        room = Counter({place: len(devices) for place, devices in self._free.items()})
        for spare, left in self._leaving.items():
            room[spare.machine, self._kind(spare)] += left
        copies = self._copies.copy()
        for spare in leaving:
            room[spare.machine, d.device_kind] += len(spare.devices)
            copies[spare.deployment, spare.machine] -= 1
        room[machine, d.device_kind] -= d.gpus_per_copy
        copies[d.name, machine] += 1
        returns_soon = d.device_kind in self._unsure  # a machine that does not answer now
        return all(
            self._survive(failed, room, copies, self._needed)
            or not (returns_soon or self._survive(failed, room, copies, self._covered_floors))
            for failed in self._answering
        )

    def _survive(self, failed: str, room: Counter, copies: Counter, stay: Mapping[str, int]) -> bool:
        """When this machine fails: is there room on the others for the copies of covered floors that it takes along?
        Copies above those that `stay` make room."""
        room = Counter({place: devices for place, devices in room.items() if place[0] != failed})
        lost = []
        for name, d in self._deployments.items():
            left = {machine: copies[name, machine] for machine in self._answering - {failed}}
            lost += [d] * min(copies[name, failed], max(0, self._covered_floors[name] - sum(left.values())))
            spare = sum(left.values()) - stay[name]
            for machine, count in left.items():
                leave = min(count, max(0, spare))
                room[machine, d.device_kind] += leave * d.gpus_per_copy
                spare -= leave
        return _fits(lost, room)


def _fits(lost: list[ManagedDeployment], free: Counter) -> bool:
    """Is there room for one copy of each? The largest go first, each to the machine that it fills best."""
    for d in sorted(lost, key=lambda d: -d.gpus_per_copy):
        rooms = [place for place, count in free.items() if place[1] == d.device_kind and count >= d.gpus_per_copy]
        if not rooms:
            return False
        free[min(rooms, key=free.__getitem__)] -= d.gpus_per_copy
    return True
