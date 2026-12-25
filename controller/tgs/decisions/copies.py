"""How many copies with devices of their own a deployment needs. The scaler and the replay count in the same way."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..settings import Company, Deployment, ManagedDeployment, ScaledDeployment, Scaler
from .traffic import Traffic

LATEST_MINUTES = 3  # an older last value counts as missing


@dataclass(frozen=True)
class Past:
    """What the history of a deployment says."""

    floor: int = 0  # as measured_floor
    is_new: bool = False  # not measured for the whole history yet


@dataclass(frozen=True)
class Need:
    """The demand decides, between the limits."""

    floor: int  # these copies come first, and their place on another machine is kept free
    ceiling: int
    at_least: int = 0
    demand: float | None = None  # copies' worth of traffic now; None: the metrics are missing or old
    highest: float | None = None  # demand of the recent minutes; None: unknown, or requests waited in one of them
    full: bool = False  # requests wait inside the copies now
    cause: str = ""  # of the limits, when it is not the demand

    def wanted(self, rule: Scaler, held: int, serving: int) -> int:
        """Up at `add_at_load`, or by one when the copies are full. Down by one when the others would have carried each
        of the recent minutes at `load_after_removal`. Without metrics, as many as there are.

        `held` counts the copies that start or drain too. So a copy that is ready just after a peak still
        serves, and a draining copy returns to the route when the load does. Full copies get one more than those that
        are `serving`: the next one only when that one serves too.
        """
        want = held
        needed = 0 if self.demand is None else copies_for(self.demand, rule.add_at_load)
        if self.full:
            needed = max(needed, serving + 1)
        if needed > held:
            want = needed
        elif self.highest is not None and self.highest <= rule.load_after_removal * (held - 1):
            want = held - 1
        return min(max(want, self.floor, self.at_least), self.ceiling)

    def why(self, want: int) -> str:
        demand, highest = ("unknown" if v is None else f"{v:.2f}" for v in (self.demand, self.highest))
        causes = [self.cause] if self.cause else []
        causes += [f"demand {demand} copies, highest {highest}"]
        causes += ["requests wait in its copies"] if self.full else []
        return f"{', '.join(causes)}, at least {max(self.floor, self.at_least)}, at most {self.ceiling}, wants {want}"


def need_of(company: Company, d: ManagedDeployment, past: Past = Past(), recent: Traffic | None = None) -> Need:
    """A fixed number stays. `auto` follows the traffic of the `recent` minutes, up to the planned copies. Without these
    minutes, it keeps the copies it has.

    All planned copies run while the deployment is new. After that, one that may share a GPU has copies of its own only
    while it is too busy to share.
    """
    if d.copies != "auto":
        count = 0 if d.tier == "sleep_group" else d.copies
        return Need(count, count)
    rule, planned = company.scaler, planned_copies(d)
    # In a sleep group, no copy is a must: the sleeping ones answer.
    floor = 0 if d.tier == "sleep_group" else min(max(least_copies(d), past.floor), planned)
    if past.is_new:
        return Need(floor, planned, at_least=planned, cause="new, so all planned copies run")
    if recent is None:
        return Need(floor, planned)
    at_least, cause = 0, ""
    if d.tier == "sleep_group":
        too_busy = too_busy_to_share(recent, d.average_rps, company.placement.idle_share, rule.add_at_load)
        if too_busy is None:
            return Need(floor, planned)
        if not too_busy:
            return Need(0, 0, cause="quiet enough to share a GPU")
        at_least, cause = 1, "too busy to share a GPU"
    demands = recent.demands(d.average_rps)
    latest = [v for v in demands[-LATEST_MINUTES:] if not math.isnan(v)]
    waited = [wait > long_wait_s(company, d) for wait in recent.wait_s]
    return Need(
        floor,
        planned,
        at_least,
        demand=latest[-1] if latest else None,
        highest=None if any(waited) or any(map(math.isnan, demands)) else max(demands),
        full=waited[-1],
        cause=cause,
    )


def too_busy_to_share(recent: Traffic, average_rps: float, idle_share: float, load: float) -> bool | None:
    """Was one copy not enough for it, or had it requests in progress for more of the time than a deployment in a sleep
    group may?

    None: the minutes without data could change the answer.
    """
    minutes = recent.in_progress
    busy, unknown = sum(v > 0 for v in minutes), sum(map(math.isnan, minutes))
    allowed = (1 - idle_share) * len(minutes)
    if busy > allowed or any(demand > load for demand in recent.demands(average_rps)):
        return True
    return False if busy + unknown <= allowed else None


def long_wait_s(company: Company, d: Deployment) -> float:
    """Of a request inside a copy. A longer one says that the copies are full, whatever size the record gives them."""
    return company.scaler.add_at_wait * d.accepted_wait_s


def copies_for(demand: float, load: float) -> int:
    return math.ceil(demand / load - 1e-9)


def least_copies(d: Deployment) -> int:
    """Two, on two machines, when no outage is accepted. A sleep group has its own second copy."""
    return 2 if d.outage_accepted is False and d.tier != "sleep_group" else 1


def planned_copies(d: ScaledDeployment) -> int:
    """For the peak that its team expects: one copy is large enough for the average traffic."""
    return max(least_copies(d), copies_for(d.peak_to_average, 1))


def measured_floor(d: ScaledDeployment, past: Traffic, load: float) -> int:
    """Enough for the lowest hour, and enough spare capacity for the fastest rise while a copy starts."""
    counts = [least_copies(d)]
    hours = [past.rps[i : i + 60] for i in range(0, len(past.rps), 60)]
    averages = [sum(h) / 60 for h in hours if len(h) == 60 and not any(map(math.isnan, h))]
    if averages:
        counts.append(copies_for(min(averages) / d.average_rps, load))
    rise = _fastest_rise(past.rps, math.ceil(d.copy_start_s / 60))
    counts.append(copies_for(rise / d.average_rps, 1 - load))
    return max(counts)


def _fastest_rise(rps: Sequence[float], window: int) -> float:
    rises = (
        rps[j] - rps[i]
        for i in range(len(rps))
        for j in range(i + 1, min(i + window, len(rps) - 1) + 1)
        if not math.isnan(rps[i]) and not math.isnan(rps[j])
    )
    return max(0.0, max(rises, default=0.0))
