"""The design's rules as pure functions: traffic, floor, ceiling, placement and headroom."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from .settings import Capacity, Company, Deployment, GpuType, Placement, ScaledDeployment, Slice

Tier = Literal["whole_gpu", "slice", "sleep_group"]  # the same words as Deployment.setup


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

    def last(self, minutes: int) -> Traffic:
        return Traffic(self.rps[-minutes:], self.in_progress[-minutes:])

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


def demand(rps: float, in_progress: float, capacity: Capacity) -> float:
    """Copies' worth of work. Requests in progress count too: finished requests stop rising at overload."""
    values = [v for v in (rps / capacity.rps, in_progress / capacity.concurrent) if not math.isnan(v)]
    return max(values, default=math.nan)


def copies_for(demand_in_copies: float, load: float) -> int:
    return math.ceil(demand_in_copies / load - 1e-9)


# --- Floor and ceiling ------------------------------------------------------


@dataclass(frozen=True)
class Floor:
    copies: int
    reason: str


def least_copies(deployment: Deployment) -> int:
    return 2 if deployment.outage_accepted is False else 1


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


def floor_at(measured: int, deployment: Deployment, now: datetime) -> int:
    """The measured floor, or a planned floor from one copy start before its window to its end."""
    lead = timedelta(seconds=deployment.copy_start_s or 0)
    planned = [p.copies for p in deployment.planned_floors if p.start - lead <= now < p.end]
    return max([measured, *planned])


def ceiling(deployment: ScaledDeployment, floor: int) -> int:
    return max(floor, copies_for(deployment.forecast_peak_rps / deployment.capacity.rps, 1))


# --- Placement --------------------------------------------------------------


@dataclass(frozen=True)
class Answer:
    question: str
    passed: bool | None  # None: the input is missing
    detail: str


@dataclass(frozen=True)
class Suggestion:
    tier: Tier | None  # None: inputs are missing
    sleep_test: tuple[Answer, ...]
    slice_test: tuple[Answer, ...]
    slice: Slice | None = None  # the smallest that fits, when that is the tier

    @property
    def missing(self) -> list[str]:
        """The inputs that keep the rule from suggesting a tier."""
        if self.tier is not None:
            return []
        open_test = self.slice_test if any(a.passed is False for a in self.sleep_test) else self.sleep_test
        return [a.detail for a in open_test if a.passed is None]


def suggest_tier(deployment: Deployment, traffic: Traffic, gpu: GpuType, rule: Placement, load: float) -> Suggestion:
    """The sleep test, then the slice test, else whole GPUs."""
    sleep = _sleep_test(deployment, traffic, rule, load)
    slices, smallest = _slice_test(deployment, gpu)
    tier: Tier | None = None
    if all(a.passed for a in sleep):
        tier = "sleep_group"
    elif any(a.passed is False for a in sleep):
        if all(a.passed for a in slices):
            tier = "slice"
        elif any(a.passed is False for a in slices):
            tier = "whole_gpu"
    return Suggestion(tier, tuple(sleep), tuple(slices), smallest if tier == "slice" else None)


def _sleep_test(d: Deployment, traffic: Traffic, rule: Placement, load: float) -> list[Answer]:
    answers = [
        Answer("Runs on vLLM", d.engine == "vllm", d.engine),
        _known("Shares a GPU with other teams", d.needs_isolation, "needs_isolation", lambda v: not v),
        _one_gpu(d),
    ]
    idle_question, peak_question = "Idle at least half the time", "One copy serves the peak"
    if d.new:
        answers += [Answer(q, True, "new deployment, no history") for q in (idle_question, peak_question)]
    elif not traffic.known_minutes:
        answers += [Answer(q, None, "traffic history") for q in (idle_question, peak_question)]
    else:
        idle = idle_share(traffic, rule.idle_after_minutes)
        answers.append(Answer(idle_question, idle >= rule.idle_share, f"idle {idle:.0%}"))
        if d.capacity is None:
            answers.append(Answer(peak_question, None, "capacity"))
        else:
            peak = max(v for v in traffic.demands(d.capacity) if not math.isnan(v))
            answers.append(Answer(peak_question, peak < load, f"peak {peak:.0%} of one copy"))
    answers.append(_wake_answer(d, rule))
    answers.append(_known("Accepts an outage", d.outage_accepted, "outage_accepted", bool))
    return answers


def _wake_answer(d: Deployment, rule: Placement) -> Answer:
    question = "Accepts its wake time"
    wake, source = d.wake_time_s, "measured"
    if wake is None and d.weights_gb is not None:
        fitting = [e.seconds for e in rule.wake_estimates if d.weights_gb <= e.weights_gb_up_to]
        wake, source = min(fitting, default=None), "estimate"
    if d.accepted_wait_s is None or wake is None:
        return Answer(question, None, "accepted_wait_s" if d.accepted_wait_s is None else "wake_time_s")
    return Answer(question, d.accepted_wait_s >= wake, f"wake {wake:g} s ({source}), accepts {d.accepted_wait_s:g} s")


def _slice_test(d: Deployment, gpu: GpuType) -> tuple[list[Answer], Slice | None]:
    one_gpu = _one_gpu(d)
    question = "Weights fill at most half a slice"
    if d.weights_gb is None:
        return [one_gpu, Answer(question, None, "weights_gb")], None
    fitting = [s for s in gpu.slices if d.weights_gb <= s.memory_gb / 2]
    smallest = min(fitting, key=lambda s: s.memory_gb, default=None)
    detail = f"{d.weights_gb:g} GB" + (f" → {smallest.profile}" if smallest else ", no slice is large enough")
    return [one_gpu, Answer(question, smallest is not None, detail)], smallest


def _one_gpu(d: Deployment) -> Answer:
    return Answer("One copy fits one GPU", d.gpus_per_copy == 1, f"{d.gpus_per_copy} GPUs per copy")


def _known(question: str, value: bool | None, field: str, passes) -> Answer:
    if value is None:
        return Answer(question, None, field)
    return Answer(question, passes(value), f"{field}: {'yes' if value else 'no'}")


# --- Headroom (N+1 rule) ----------------------------------------------------


def covered(company: Company, deployment: Deployment) -> bool:
    """Its floor copies have room elsewhere when their machine fails."""
    return company.scaler.headroom_scope == "all" or deployment.outage_accepted is False


def lost_floor_copies(copies_on: Mapping[str, int], failed: str, floor: int) -> int:
    """Floor copies to start elsewhere when the machine `failed` fails."""
    here = copies_on.get(failed, 0)
    return min(here, max(0, floor - (sum(copies_on.values()) - here)))


@dataclass(frozen=True)
class Need:
    """Room for one copy: `gpus` free GPUs of one type, all on one machine."""

    gpu_type: str
    gpus: int


def fits(needs: Iterable[Need], free: Mapping[str, int], gpu_types: Mapping[str, str]) -> bool:
    """Place the largest copies first, each on the machine it fills best."""
    left = dict(free)
    for need in sorted(needs, key=lambda n: -n.gpus):
        rooms = [m for m, count in left.items() if gpu_types[m] == need.gpu_type and count >= need.gpus]
        if not rooms:
            return False
        left[min(rooms, key=lambda m: left[m])] -= need.gpus
    return True


def survives_any_failure(
    covered: Mapping[str, Sequence[Need]], free: Mapping[str, int], gpu_types: Mapping[str, str]
) -> bool:
    """The N+1 rule: whichever machine fails, its covered floor copies fit on the others."""
    return all(
        fits(needs, {m: count for m, count in free.items() if m != failed}, gpu_types)
        for failed, needs in covered.items()
    )
