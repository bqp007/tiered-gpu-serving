"""What the traffic of a deployment says: how busy it is, and how many copies' worth of work it brings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import takewhile

MINUTES_A_DAY = 24 * 60
GAP_SHARE = 0.1  # of the history: a longer time without data at its start means that the deployment is new


@dataclass(frozen=True)
class Traffic:
    """One value per minute, oldest first; nan where there is no data."""

    rps: Sequence[float]
    in_progress: Sequence[float]
    wait_s: Sequence[float]  # inside a copy, before a request runs. nan also when no request came

    @property
    def known_minutes(self) -> int:
        return sum(not math.isnan(v) for v in self.rps)

    @property
    def peak_rps(self) -> float:
        return max((v for v in self.rps if not math.isnan(v)), default=math.nan)

    @property
    def average_rps(self) -> float:
        known = [v for v in self.rps if not math.isnan(v)]
        return sum(known) / len(known) if known else math.nan

    @property
    def complete(self) -> bool:
        """Was the deployment measured from the start on?"""
        return sum(1 for _ in takewhile(math.isnan, self.rps)) <= GAP_SHARE * len(self.rps)

    def until(self, minute: int, before: int) -> Traffic:
        """That minute and the ones `before` it. Nothing is known of the time before the first one."""

        def part(values: Sequence[float]) -> list[float]:
            return [values[i] if i >= 0 else math.nan for i in range(minute - before, minute + 1)]

        return Traffic(part(self.rps), part(self.in_progress), part(self.wait_s))

    def demands(self, average_rps: float) -> list[float]:
        """In copies' worth of traffic: one copy is large enough for the average that the record states."""
        return [rps / average_rps for rps in self.rps]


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
