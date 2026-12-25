"""Which tier fits a deployment, and why."""

from __future__ import annotations

from dataclasses import dataclass

from ..settings import Deployment, GpuType, Placement, Slice, Tier
from .traffic import Traffic, idle_share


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
    """The sleep test, then the slice test, else GPUs of its own."""
    sleep = _sleep_test(deployment, traffic, rule, load)
    slices, smallest = _slice_test(deployment, gpu, rule)
    tier: Tier | None = None
    if all(a.passed for a in sleep):
        tier = "sleep_group"
    elif any(a.passed is False for a in sleep):
        if all(a.passed for a in slices):
            tier = "warm_slice"
        elif any(a.passed is False for a in slices):
            tier = "dedicated"
    return Suggestion(tier, tuple(sleep), tuple(slices), smallest if tier == "warm_slice" else None)


def _sleep_test(d: Deployment, traffic: Traffic, rule: Placement, load: float) -> list[Answer]:
    answers = [
        Answer("Runs on vLLM", d.engine == "vllm", d.engine),
        Answer("Its team lets it share a GPU", d.may_share, f"may_share: {'yes' if d.may_share else 'no'}"),
        _one_gpu(d),
    ]
    idle_question = f"Idle at least {rule.idle_share:.0%} of the time"
    if traffic.known_minutes:
        idle = idle_share(traffic, rule.idle_after_minutes)
        answers.append(Answer(idle_question, idle >= rule.idle_share, f"idle {idle:.0%}"))
    else:
        answers.append(Answer(idle_question, None, "traffic history"))
    answers.append(_peak_answer(d, traffic, load))
    answers.append(_wake_answer(d, rule))
    outage = (
        "outage_accepted" if d.outage_accepted is None else f"outage_accepted: {'yes' if d.outage_accepted else 'no'}"
    )
    answers.append(Answer("Accepts an outage", d.outage_accepted, outage))
    return answers


def _peak_answer(d: Deployment, traffic: Traffic, load: float) -> Answer:
    question = "One copy serves the peak"
    if d.copies == "auto":
        return Answer(question, True, "the scaler starts more copies")
    if not traffic.known_minutes:
        return Answer(question, None, "traffic history")
    if d.average_rps is None:
        return Answer(question, None, "average_rps")
    peak = traffic.peak_rps / d.average_rps
    return Answer(question, peak <= load, f"peak {peak:.0%} of one copy")


def _wake_answer(d: Deployment, rule: Placement) -> Answer:
    question = "Accepts the wait for a wake"
    if d.weights_gb is None:
        return Answer(question, None, "weights_gb")
    wake = 2 * d.weights_gb / rule.copy_gb_per_s  # another model of its size goes to sleep first
    return Answer(question, d.accepted_wait_s >= wake, f"about {wake:.1f} s, accepts {d.accepted_wait_s:g} s")


def _slice_test(d: Deployment, gpu: GpuType, rule: Placement) -> tuple[list[Answer], Slice | None]:
    one_gpu = _one_gpu(d)
    question = f"Weights fill at most {rule.slice_weights_share:.0%} of a slice"
    if d.weights_gb is None:
        return [one_gpu, Answer(question, None, "weights_gb")], None
    fitting = [s for s in gpu.slices if d.weights_gb <= s.memory_gb * rule.slice_weights_share]
    smallest = min(fitting, key=lambda s: s.memory_gb, default=None)
    detail = f"{d.weights_gb:g} GB" + (f" → {smallest.profile}" if smallest else ", no slice is large enough")
    return [one_gpu, Answer(question, smallest is not None, detail)], smallest


def _one_gpu(d: Deployment) -> Answer:
    return Answer("One copy fits one GPU", d.gpus_per_copy == 1, f"{d.gpus_per_copy} GPUs per copy")
