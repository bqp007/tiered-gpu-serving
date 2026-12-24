"""How many copies a deployment has: at least, at most, and with room for the loss of a machine."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .settings import Company, Deployment, ManagedDeployment
from .traffic import Traffic, busy_share


def copies_for(demand_in_copies: float, load: float) -> int:
    return math.ceil(demand_in_copies / load - 1e-9)


@dataclass(frozen=True)
class Floor:
    copies: int
    reason: str


def least_copies(d: Deployment) -> int:
    """Two, on two machines, when no outage is accepted. A sleep group has its own second copy."""
    return 2 if d.outage_accepted is False and d.tier != "sleep_group" else 1


def measured_floor(deployment: Deployment, traffic: Traffic, load: float) -> Floor:
    """The floor rule: the largest of four counts."""
    counts = [Floor(1, "one warm copy")]
    if least_copies(deployment) == 2:
        counts.append(Floor(2, "no outage accepted: 2 copies on different machines"))
    capacity = deployment.capacity
    if capacity is not None and traffic.known_minutes:
        hours = [traffic.rps[i : i + 60] for i in range(0, len(traffic.rps), 60)]
        averages = [sum(h) / 60 for h in hours if len(h) == 60 and not any(math.isnan(v) for v in h)]
        if averages:
            counts.append(Floor(copies_for(min(averages) / capacity.rps, load), "lowest hourly load"))
        if deployment.copy_start_s is not None:
            rise = _fastest_rise(traffic.rps, math.ceil(deployment.copy_start_s / 60))
            counts.append(Floor(copies_for(rise / capacity.rps, 1 - load), "fastest rise in one copy start"))
    return max(counts, key=lambda c: c.copies)


def _fastest_rise(rps: Sequence[float], window: int) -> float:
    rises = (
        rps[j] - rps[i]
        for i in range(len(rps))
        for j in range(i + 1, min(i + window, len(rps) - 1) + 1)
        if not math.isnan(rps[i]) and not math.isnan(rps[j])
    )
    return max(0.0, max(rises, default=0.0))


@dataclass(frozen=True)
class Bounds:
    """Copies with devices of their own. The load decides between the two."""

    floor: int
    ceiling: int


def bounds(d: ManagedDeployment, floor: int, busy: bool | None) -> Bounds:
    """A fixed number stays. `auto` follows the load, never above what the forecast peak needs.

    A deployment of a sleep group has no copy of its own, except with `auto` one while it is too `busy` to share. When
    that is unknown (None), it keeps what it has.
    """
    if d.tier == "sleep_group":
        if d.copies != "auto" or busy is False:
            return Bounds(0, 0)
        return Bounds(1 if busy else 0, 1)
    if d.copies != "auto":
        return Bounds(d.copies, d.copies)
    ceiling = max(least_copies(d), copies_for(d.forecast_peak_rps / d.capacity.rps, 1))
    return Bounds(min(floor, ceiling), ceiling)


def too_busy_to_share(company: Company, recent: Traffic) -> bool:
    return busy_share(recent) > 1 - company.placement.idle_share


# --- Headroom (N+1 rule) ----------------------------------------------------


def covered(company: Company, d: Deployment) -> bool:
    """Its floor copies have room elsewhere when their machine fails. In a sleep group, the second copy covers it."""
    return d.tier != "sleep_group" and (company.scaler.headroom_scope == "all" or d.outage_accepted is False)


def lost_floor_copies(copies_on: Mapping[str, int], failed: str, floor: int) -> int:
    """Floor copies to start elsewhere when the machine `failed` fails."""
    here = copies_on.get(failed, 0)
    return min(here, max(0, floor - (sum(copies_on.values()) - here)))


@dataclass(frozen=True)
class Need:
    """Room for one copy: `count` free devices of one kind, all on one machine."""

    kind: str
    count: int


Free = Mapping[tuple[str, str], int]  # by machine and kind of device


def fits(needs: Iterable[Need], free: Free) -> bool:
    """Place the largest copies first, each on the machine it fills best."""
    left = dict(free)
    for need in sorted(needs, key=lambda n: -n.count):
        rooms = [place for place, count in left.items() if place[1] == need.kind and count >= need.count]
        if not rooms:
            return False
        left[min(rooms, key=left.__getitem__)] -= need.count
    return True


def survives_any_failure(covered: Mapping[str, Sequence[Need]], free: Free) -> bool:
    """The N+1 rule: whichever machine fails, its covered floor copies fit on the others."""
    return all(
        fits(needs, {place: count for place, count in free.items() if place[0] != failed})
        for failed, needs in covered.items()
    )
