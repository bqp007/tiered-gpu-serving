"""Is a copy starting, ready, silent or failed? From what one look learned, and since when the copy is silent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..fleet import Copy, State
from ..settings import Scaler

AVOID_FOR = timedelta(hours=1)  # a device on which a copy did not start


@dataclass(frozen=True)
class Seen:
    """What one look learned about a copy."""

    deployment: str
    machine: str
    devices: tuple[str, ...]
    url: str
    runs: bool  # its container
    started: datetime
    current: bool  # started from the compose file that is there now
    healthy: bool  # /health answers, to this machine or to Traefik
    metrics: str  # the page, empty without an answer
    listed: bool  # in the route of its deployment


@dataclass(frozen=True)
class Verdict:
    """As in Fleet."""

    copies: tuple[Copy, ...]
    unsure: frozenset[str]
    failed: frozenset[str]
    doubtful: frozenset[tuple[str, str]]


class Health:
    """Remembers since when a machine or a copy is silent, which copies were ready, and where a copy did not start."""

    def __init__(self) -> None:
        self._silent_since: dict[str, datetime] = {}  # by machine, and by URL of a copy
        self._was_ready: set[tuple[str, datetime]] = set()  # URL and start of a copy
        self._no_start: dict[tuple[str, str], datetime] = {}  # device → when a copy did not start on it

    def judge(self, rule: Scaler, machines: Mapping[str, bool], seen: Sequence[Seen], now: datetime) -> Verdict:
        """`machines` says which ones answered."""
        requests = {s.url: requests_in(s.metrics, s.deployment) for s in seen}
        # A new copy is ready only when its metrics name its deployment: another server may answer on its port.
        answers = {s.url: s.healthy and (s.listed or requests[s.url] is not None) for s in seen}
        silent = [key for key, answer in {**machines, **answers}.items() if not answer]
        self._silent_since = {key: self._silent_since.get(key, now) for key in silent}
        self._was_ready &= {(s.url, s.started) for s in seen}
        self._was_ready |= {(s.url, s.started) for s in seen if answers[s.url]}

        copies = []
        for s in seen:
            state = self._state(rule, s, now)
            copies.append(Copy(s.deployment, s.machine, s.devices, s.url, state, requests[s.url], s.current))
            if state == "failed" and not s.listed:
                self._no_start |= {(s.machine, device): now for device in s.devices}
        self._no_start = {device: at for device, at in self._no_start.items() if now - at < AVOID_FOR}
        quiet = {name for name, answered in machines.items() if not answered}
        failed = frozenset(name for name in quiet if self._silent_for(name, now) >= _failed_after(rule))
        return Verdict(tuple(copies), frozenset(quiet - failed), failed, frozenset(self._no_start))

    def _state(self, rule: Scaler, seen: Seen, now: datetime) -> State:
        if not seen.runs:
            return "failed"
        if seen.url not in self._silent_since:
            return "ready"
        silent = self._silent_for(seen.url, now)
        start = timedelta(minutes=rule.start_timeout_minutes)
        if loads_again(seen.metrics, seen.deployment) and silent < start:
            return "starting"
        if not seen.listed and now - seen.started < start:
            return "silent" if (seen.url, seen.started) in self._was_ready else "starting"
        return "silent" if silent < _failed_after(rule) else "failed"

    def _silent_for(self, key: str, now: datetime) -> timedelta:
        return now - self._silent_since[key]


def _failed_after(rule: Scaler) -> timedelta:
    return timedelta(minutes=rule.failed_after_minutes)


def requests_in(metrics: str, deployment: str) -> float | None:
    """Requests that vLLM runs or keeps waiting. None without them, also when another model answers on this port."""
    names = ("vllm:num_requests_running", "vllm:num_requests_waiting")
    lines = [line for line in metrics.splitlines() if line.split("{")[0] in names]
    values = [float(line.rsplit(" ", 1)[1]) for line in lines if f'model_name="{deployment}"' in line]
    return sum(values) if values else None


def loads_again(metrics: str, deployment: str) -> bool:
    """tgs-gpu starts a server again that ended."""
    states = [f'tgs_gpu_state{{model_name="{deployment}",state="{state}"}}' for state in ("off", "loading")]
    return any(state in metrics for state in states)
