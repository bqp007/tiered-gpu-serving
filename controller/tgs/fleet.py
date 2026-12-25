"""What runs, and the steps that change it: the words that the scaler, `tgs apply`, the replay and the checks share."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Literal

from .settings import Company

# --- What runs --------------------------------------------------------------

State = Literal[
    "starting",
    "ready",
    "silent",  # it was ready and gives no good answer now, but not for long enough to count as failed
    "failed",
]


@dataclass(frozen=True)
class Copy:
    deployment: str
    machine: str
    devices: tuple[str, ...]  # GPUs, or one slice. The first one identifies the copy on its machine
    url: str
    state: State
    in_progress: float | None = None  # requests inside it; None: unknown
    current: bool = True  # False: its compose file has changed since it started


@dataclass(frozen=True)
class Route:
    """Where one Traefik instance sends a deployment's requests: its copies with devices of their own."""

    urls: frozenset[str]
    rule: str | None = None  # which requests are for the deployment
    max_body_bytes: int | None = None  # of a request
    sleeping: bool = False  # what these copies cannot take goes to its copies in sleep groups


@dataclass(frozen=True)
class Fleet:
    copies: tuple[Copy, ...]  # on the machines that answer
    free: Mapping[tuple[str, str], tuple[str, ...]]  # unused devices, by machine that answers and kind
    unsure: frozenset[str]  # machines that do not answer, but not for long enough to count as failed
    failed: frozenset[str]  # machines that have not answered for long enough
    routes: tuple[Mapping[str, Route] | None, ...]  # per Traefik instance; None: it did not answer
    reached: frozenset[str] = frozenset()  # URLs whose health check in Traefik is good
    doubtful: frozenset[tuple[str, str]] = frozenset()  # machine and device where a copy did not start
    sleeping: frozenset[str] = frozenset()  # deployments with a copy in a sleep group that can answer
    errors: Mapping[str, str] = field(default_factory=dict)  # by machine or router that does not answer: why


def free_devices(company: Company, taken: Mapping[str, Collection[str]]) -> dict[tuple[str, str], tuple[str, ...]]:
    """As in Fleet, from the devices in use on each machine that answers."""
    free: dict[tuple[str, str], tuple[str, ...]] = {}
    for name, used in taken.items():
        for device, kind in company.machines[name].devices.items():
            free[name, kind] = (*free.get((name, kind), ()), *([] if device in used else [device]))
    return free


# --- What changes it --------------------------------------------------------


@dataclass(frozen=True)
class SetRoute:
    deployment: str
    urls: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class RemoveRoute:
    """Of a deployment that is gone."""

    deployment: str


@dataclass(frozen=True)
class Start:
    deployment: str
    machine: str
    devices: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Stop:
    deployment: str
    machine: str
    device: str  # the copy's first one
    reason: str


Action = SetRoute | RemoveRoute | Start | Stop
