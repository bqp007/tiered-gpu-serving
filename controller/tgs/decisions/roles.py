"""What each copy of a deployment does now: it serves, waits, starts or has failed."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from ..fleet import Copy, Fleet
from ..settings import Company
from .placement import Held


@dataclass
class Roles:
    """One deployment's copies by role."""

    serving: list[Copy] = field(default_factory=list)  # in the route
    waiting: list[Copy] = field(default_factory=list)  # ready, not in the route: new, or draining
    starting: list[Copy] = field(default_factory=list)  # or silent, and not in the route
    failed: list[Copy] = field(default_factory=list)
    unsure: list[tuple[str, str]] = field(default_factory=list)  # listed: machine that does not answer now, URL
    away: list[tuple[str, str]] = field(default_factory=list)  # on a failed machine, but Traefik still reaches them
    foreign_urls: list[str] = field(default_factory=list)  # listed, but no copy that `tgs` started

    @staticmethod
    def of(name: str, fleet: Fleet, company: Company) -> Roles:
        has = Roles()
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

    def without(self, leaving: Collection[Copy]) -> Roles:
        lists = {name: getattr(self, name) for name in ("serving", "waiting", "starting")}
        return replace(self, **{name: [c for c in copies if c not in leaving] for name, copies in lists.items()})
