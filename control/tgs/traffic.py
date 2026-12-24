"""What the traffic of a deployment says: how busy it is, and how many copies' worth of work it brings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .settings import Capacity


@dataclass(frozen=True)
class Traffic:
    """One value per minute, oldest first; nan where there is no data."""

    rps: Sequence[float]
    in_progress: Sequence[float]

    @property
    def known_minutes(self) -> int:
        return sum(not math.isnan(v) for v in self.rps)

    @property
    def peak_rps(self) -> float:
        return max((v for v in self.rps if not math.isnan(v)), default=0.0)

    @property
    def average_rps(self) -> float:
        known = [v for v in self.rps if not math.isnan(v)]
        return sum(known) / len(known) if known else 0.0

    def before(self, minute: int, count: int) -> Traffic:
        """The last `count` minutes before `minute`."""
        window = slice(max(0, minute - count), minute)
        return Traffic(self.rps[window], self.in_progress[window])

    def demands(self, capacity: Capacity) -> list[float]:
        return [demand(rps, busy, capacity) for rps, busy in zip(self.rps, self.in_progress, strict=True)]


def active_minutes(traffic: Traffic, idle_after: int) -> list[bool]:
    """A minute is idle when no request arrived or was in progress in the previous `idle_after` minutes."""
    active, last_busy = [], -math.inf
    for i, (rps, in_progress) in enumerate(zip(traffic.rps, traffic.in_progress, strict=True)):
        if rps > 0 or in_progress > 0:
            last_busy = i
        active.append(i - last_busy < idle_after)
    return active


def idle_share(traffic: Traffic, idle_after: int) -> float:
    """Share of the minutes with data that are idle."""
    active = active_minutes(traffic, idle_after)
    known = [a for a, rps in zip(active, traffic.rps, strict=True) if not math.isnan(rps)]
    return known.count(False) / len(known) if known else 0.0


def busy_share(traffic: Traffic) -> float:
    """Share of the minutes in which requests were in progress. A minute without data counts as quiet."""
    return sum(v > 0 for v in traffic.in_progress) / len(traffic.in_progress)


def demand(rps: float, in_progress: float, capacity: Capacity) -> float:
    """Copies' worth of work. Requests in progress count too: finished requests stop rising at overload."""
    values = [v for v in (rps / capacity.rps, in_progress / capacity.concurrent) if not math.isnan(v)]
    return max(values, default=math.nan)
