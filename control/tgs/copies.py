"""How many copies with devices of their own a deployment needs. The scaler and the replay count in the same way."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .settings import Company, Deployment, ManagedDeployment, Scaler
from .traffic import Traffic

LATEST_MINUTES = 3  # an older last value counts as missing


@dataclass(frozen=True)
class Need:
    """The demand decides between the floor and the ceiling."""

    floor: int
    ceiling: int
    demand: float | None = None  # copies' worth of work now; None: the metrics are missing or old
    highest: float | None = None  # demand of the recent minutes; None: some of them are unknown
    sharing: str | None = None  # for a deployment of a sleep group, in place of its demand

    def wanted(self, rule: Scaler, held: int) -> int:
        """Up at 70% load, down by one after 30 minutes under 30%. Without metrics, as many as there are.

        `held` counts the copies that start or drain too. So a copy that is ready just after a peak still
        serves, and a draining copy returns to the route when the load does.
        """
        want = held
        needed = 0 if self.demand is None else copies_for(self.demand, rule.add_at_load)
        if needed > held:
            want = needed
        elif self.highest is not None and self.highest < rule.remove_below_load * held:
            want = held - 1
        return min(max(want, self.floor), self.ceiling)

    def why(self, want: int) -> str:
        demand, highest = ("unknown" if v is None else f"{v:.2f}" for v in (self.demand, self.highest))
        cause = self.sharing or f"demand {demand} copies, highest {highest}"
        return f"{cause}, at least {self.floor}, at most {self.ceiling}, wants {want}"


def need_of(company: Company, d: ManagedDeployment, floor: int = 1, recent: Traffic | None = None) -> Need:
    """A fixed number stays. `auto` follows the traffic of the `recent` minutes, never above what the forecast peak
    needs. Without these minutes, it keeps the copies it has.

    A deployment of a sleep group has no copy of its own, except with `auto` one while it is too busy to share.
    """
    if d.tier == "sleep_group":
        busy = None if recent is None else too_busy_to_share(recent, company.placement.idle_share)
        if d.copies != "auto" or busy is False:
            return Need(0, 0, sharing="can share a GPU")
        if busy:
            return Need(1, 1, sharing="too busy to share a GPU")
        return Need(0, 1, sharing="unknown if it can share a GPU")
    if d.copies != "auto":
        return Need(d.copies, d.copies)
    ceiling = max(least_copies(d), copies_for(d.forecast_peak_rps / d.capacity.rps, 1))
    floor = min(max(least_copies(d), floor), ceiling)
    return Need(floor, ceiling, *(_demand(recent.demands(d.capacity)) if recent else ()))


def _demand(minutes: Sequence[float]) -> tuple[float | None, float | None]:
    """Now, and the highest. A gap before the latest minutes blocks a removal, not an addition."""
    earlier, latest = minutes[:-LATEST_MINUTES], [v for v in minutes[-LATEST_MINUTES:] if not math.isnan(v)]
    if not latest:
        return None, None
    return latest[-1], None if any(map(math.isnan, earlier)) else max([*earlier, *latest])


def too_busy_to_share(recent: Traffic, idle_share: float) -> bool | None:
    """Had it requests in progress for more of the time than a deployment in a sleep group may?

    None: the minutes without data could change the answer.
    """
    minutes = recent.in_progress
    busy, unknown = sum(v > 0 for v in minutes), sum(map(math.isnan, minutes))
    allowed = (1 - idle_share) * len(minutes)
    if busy > allowed:
        return True
    return False if busy + unknown <= allowed else None


def copies_for(demand: float, load: float) -> int:
    return math.ceil(demand / load - 1e-9)


def least_copies(d: Deployment) -> int:
    """Two, on two machines, when no outage is accepted. A sleep group has its own second copy."""
    return 2 if d.outage_accepted is False and d.tier != "sleep_group" else 1


def measured_floor(d: Deployment, past: Traffic, load: float) -> int:
    """Enough for the lowest hour, and enough spare capacity for the fastest rise while a copy starts."""
    counts = [least_copies(d)]
    if d.capacity is not None:
        hours = [past.rps[i : i + 60] for i in range(0, len(past.rps), 60)]
        averages = [sum(h) / 60 for h in hours if len(h) == 60 and not any(map(math.isnan, h))]
        if averages:
            counts.append(copies_for(min(averages) / d.capacity.rps, load))
        if d.copy_start_s is not None:
            rise = _fastest_rise(past.rps, math.ceil(d.copy_start_s / 60))
            counts.append(copies_for(rise / d.capacity.rps, 1 - load))
    return max(counts)


def _fastest_rise(rps: Sequence[float], window: int) -> float:
    rises = (
        rps[j] - rps[i]
        for i in range(len(rps))
        for j in range(i + 1, min(i + window, len(rps) - 1) + 1)
        if not math.isnan(rps[i]) and not math.isnan(rps[j])
    )
    return max(0.0, max(rises, default=0.0))
