"""How many copies with devices of their own a deployment needs. The scaler and the replay count in the same way."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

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
    """The demand decides, between the limits. A copy above it is a spare one."""

    floor: int  # these copies come first, and their place on another machine is kept free
    ceiling: int
    keeps_spares: bool = False  # it runs up to the ceiling, until another deployment needs a device of a spare copy
    at_least: int = 0
    demand: float | None = None  # copies' worth of traffic now; None: the metrics are missing or old
    highest: float | None = None  # demand of the recent minutes; None: unknown, or requests waited in one of them
    full: bool = False  # requests wait inside the copies now
    cause: str = ""  # of the limits, when it is not the demand

    def needed(self, rule: Scaler, held: int, serving: int) -> int:
        """One more above `add_at_load`, or when the copies are full. Of those `held`, the ones without which the others
        would have had more than `load_after_removal` in one of the recent minutes. Without metrics, all of these.

        `held` counts the copies that start or drain too. Full copies get one more than those that are `serving`: the
        next one only when that one serves too.
        """
        more = 0 if self.demand is None else copies_for(self.demand, rule.add_at_load)
        if self.full:
            more = max(more, serving + 1)
        kept = held if self.highest is None else min(held, copies_for(self.highest, rule.load_after_removal))
        return min(max(more, kept, self.floor, self.at_least), self.ceiling)

    def why(self, needed: int) -> str:
        demand, highest = ("unknown" if v is None else f"{v:.2f}" for v in (self.demand, self.highest))
        causes = [self.cause] if self.cause else []
        causes += [f"demand {demand} copies, highest {highest}"]
        causes += ["requests wait in its copies"] if self.full else []
        return f"{', '.join(causes)}, at least {max(self.floor, self.at_least)}, at most {self.ceiling}, needs {needed}"


def recent_minutes(rule: Scaler) -> int:
    """A copy leaves when it was not needed in any of the last `remove_after_minutes`. For a deployment that may share a
    GPU, the first of these minutes looks back as far again."""
    return 2 * rule.remove_after_minutes


def need_of(company: Company, d: ManagedDeployment, past: Past = Past(), recent: Traffic | None = None) -> Need:
    """A fixed number stays. With `auto`, the traffic of the `recent_minutes` says how many of the planned copies are
    needed. Without these minutes, all that run are.

    The planned copies of a new deployment are all needed. After that, one that may share a GPU gets copies of its own
    when it is too busy to share, and keeps them until it was quiet enough for `remove_after_minutes`.
    """
    if d.copies != "auto":
        count = 0 if d.tier == "sleep_group" else d.copies
        return Need(count, count)
    ceiling = planned_copies(d)
    # In a sleep group, no copy of its own is a must and none is spare: the sleeping ones answer.
    asleep = d.tier == "sleep_group"
    floor = 0 if asleep else min(max(least_copies(d), past.floor), ceiling)
    need = Need(floor, ceiling, keeps_spares=not asleep)
    if past.is_new:
        return replace(need, at_least=ceiling, cause="new, so all planned copies are needed")
    if recent is None:
        return need
    now, window = len(recent.rps) - 1, company.scaler.remove_after_minutes
    if asleep:
        share = company.placement.idle_share
        too_busy = [too_busy_to_share(recent.until(minute, window), share) for minute in range(now - window, now + 1)]
        if all(answer is False for answer in too_busy):
            return Need(0, 0, cause="quiet enough to share a GPU")
        if not too_busy[-1]:
            return replace(need, cause="not quiet for long enough to share a GPU")
        need = replace(need, at_least=1, cause="too busy to share a GPU")
    recent = recent.until(now, window)
    demands = recent.demands(d.average_rps)
    latest = [v for v in demands[-LATEST_MINUTES:] if not math.isnan(v)]
    waited = [wait > long_wait_s(company, d) for wait in recent.wait_s]
    return replace(
        need,
        demand=latest[-1] if latest else None,
        highest=None if any(waited) or any(map(math.isnan, demands)) else max(demands),
        full=waited[-1],
    )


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
    """Enough for the lowest hour: traffic that never gets low has a right to its copies."""
    counts = [least_copies(d)]
    hours = [past.rps[i : i + 60] for i in range(0, len(past.rps), 60)]
    averages = [sum(h) / 60 for h in hours if len(h) == 60 and not any(map(math.isnan, h))]
    if averages:
        counts.append(copies_for(min(averages) / d.average_rps, load))
    return max(counts)
