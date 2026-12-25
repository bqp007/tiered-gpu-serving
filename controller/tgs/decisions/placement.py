"""Which devices the missing copies get. The floors that count keep room for the loss of any one machine."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum

from ..fleet import Fleet, Start
from ..settings import Company, Deployment, ManagedDeployment


class Rank(IntEnum):
    """The order in which missing copies get devices."""

    COVERED_FLOOR = 0
    FLOOR = 1
    ABOVE_FLOOR = 2
    NEW_VERSION = 3  # replaces a copy of an old one
    LENT = 4  # to a deployment of a sleep group


@dataclass(frozen=True, order=True)
class Missing:
    """One copy to start. The fields are in the order of their weight."""

    rank: Rank
    priority: int
    above_floor: int  # 1 for the first copy above the floor, 2 for the next one
    deployment: str
    reason: str = field(compare=False)
    new_machine: bool = field(default=False, compare=False)  # only where the deployment has no copy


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
) -> tuple[list[Start], Counter[str]]:
    """The copies that start now, and per deployment the number of those without a device."""
    devices = _Devices(company, deployments, floors, fleet)
    starts: list[Start] = []
    no_room: Counter[str] = Counter()
    for copy in sorted(missing):
        start = devices.take(copy)
        if start:
            starts.append(start)
        else:
            no_room[copy.deployment] += 1
    return starts, no_room


class _Devices:
    """The free devices, and where each deployment has its copies."""

    def __init__(
        self,
        company: Company,
        deployments: Mapping[str, ManagedDeployment],
        floors: Mapping[str, int],
        fleet: Fleet,
    ):
        self._deployments, self._doubtful = deployments, fleet.doubtful
        self._free = {
            (machine, kind): sorted(devices, key=lambda device, m=machine: (m, device) in fleet.doubtful)
            for (machine, kind), devices in fleet.free.items()
        }
        self._answering = {machine for machine, _ in self._free}
        self._covered_floors = {name: floors[name] for name, d in deployments.items() if covered(company, d)}
        good = [copy for copy in fleet.copies if copy.state != "failed"]
        self._copies = Counter((copy.deployment, copy.machine) for copy in good)
        self._new_copies = Counter((copy.deployment, copy.machine) for copy in good if copy.current)

    def take(self, copy: Missing) -> Start | None:
        """None: no machine has room."""
        d = self._deployments[copy.deployment]
        machines = [m for m in self._answering if len(self._of_its_kind(d, m)) >= d.gpus_per_copy]
        if copy.new_machine:
            machines = [m for m in machines if not self._copies[d.name, m]]
        # Covered floors may use the headroom, and an update borrows it for some minutes.
        if copy.rank not in (Rank.COVERED_FLOOR, Rank.NEW_VERSION):
            machines = [m for m in machines if self._keeps_headroom(d, m)]
        if not machines:
            return None
        machine = min(machines, key=lambda m: self._preference(d, m))
        free = self._of_its_kind(d, machine)
        taken = tuple(free[: d.gpus_per_copy])
        del free[: d.gpus_per_copy]
        self._copies[d.name, machine] += 1
        self._new_copies[d.name, machine] += 1
        return Start(d.name, machine, taken, copy.reason)

    def _of_its_kind(self, d: ManagedDeployment, machine: str) -> list[str]:
        return self._free.get((machine, d.device_kind), [])

    def _preference(self, d: ManagedDeployment, machine: str) -> tuple:
        """Devices that worked before, then different machines for one deployment's copies, then the fullest machine.

        A replacement goes to a machine without a copy of the new version, so that the old copy there can leave.
        """
        free = self._of_its_kind(d, machine)
        doubts = sum((machine, device) in self._doubtful for device in free[: d.gpus_per_copy])
        return doubts, self._new_copies[d.name, machine], self._copies[d.name, machine], len(free), machine

    def _keeps_headroom(self, d: ManagedDeployment, machine: str) -> bool:
        """With one more copy there, do the covered floors still survive the loss of any one machine?"""
        free = {place: len(devices) for place, devices in self._free.items()}
        free[machine, d.device_kind] -= d.gpus_per_copy
        copies = self._copies + Counter([(d.name, machine)])
        return all(
            _fits(
                self._lost_with(failed, copies),
                {(m, kind): count for (m, kind), count in free.items() if m != failed},
            )
            for failed in self._answering
        )

    def _lost_with(self, failed: str, copies: Counter[tuple[str, str]]) -> list[ManagedDeployment]:
        """The deployment of each floor copy that has to start elsewhere when this machine fails."""
        lost = []
        for name, floor in self._covered_floors.items():
            here = copies[name, failed]
            elsewhere = sum(count for (deployment, _), count in copies.items() if deployment == name) - here
            lost += [self._deployments[name]] * min(here, max(0, floor - elsewhere))
        return lost


def _fits(lost: list[ManagedDeployment], free: dict[tuple[str, str], int]) -> bool:
    """Is there room for one copy of each? The largest go first, each to the machine that it fills best."""
    for d in sorted(lost, key=lambda d: -d.gpus_per_copy):
        rooms = [place for place, count in free.items() if place[1] == d.device_kind and count >= d.gpus_per_copy]
        if not rooms:
            return False
        free[min(rooms, key=free.__getitem__)] -= d.gpus_per_copy
    return True
