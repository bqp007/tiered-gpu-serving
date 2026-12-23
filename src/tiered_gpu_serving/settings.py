"""Company settings and deployment records: read from YAML, checked once, here."""

from __future__ import annotations

import dataclasses
import re
import types
import typing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml


class SettingsError(ValueError):
    """A settings file is wrong. The message names the file and the field."""


# --- Company settings -------------------------------------------------------


@dataclass(frozen=True)
class Slice:
    profile: str  # NVIDIA MIG profile, for example "2g.20gb"
    memory_gb: float


@dataclass(frozen=True)
class GpuType:
    memory_gb: float
    slices: tuple[Slice, ...] = ()  # slice sizes of the MIG layout; examples until Part 4 runs


@dataclass(frozen=True)
class Machine:
    address: str  # host name or IP that the scaler and the router reach
    gpu_type: str
    gpus: int
    scaler_gpus: tuple[int, ...] = ()  # the only GPUs the scaler may use


@dataclass(frozen=True)
class Queries:
    """PromQL. The first two return one series per deployment, the last two one per GPU."""

    requests_per_second: str
    requests_in_progress: str
    gpu_utilization: str  # 0 to 1
    gpu_memory_used_gb: str


@dataclass(frozen=True)
class Prometheus:
    url: str
    queries: Queries
    deployment_label: str = "model_name"
    machine_label: str = "Hostname"
    gpu_label: str = "gpu"


@dataclass(frozen=True)
class RouterInstance:
    address: str  # machine reached over SSH, where the copy list is written
    api_url: str  # Traefik API, read to confirm that a change arrived


@dataclass(frozen=True)
class Router:
    domain: str  # a deployment's host name is <deployment>.<domain>
    instances: tuple[RouterInstance, ...]


@dataclass(frozen=True)
class WakeEstimate:
    weights_gb_up_to: float
    seconds: float


@dataclass(frozen=True)
class Placement:
    """Starting values of the placement and floor rules."""

    history_days: int = 14
    pool_history_days: int = 28
    idle_after_minutes: int = 10
    idle_share: float = 0.5
    sleeping_memory_gb: float = 1.0
    wake_estimates: tuple[WakeEstimate, ...] = ()  # used until a wake time is measured


@dataclass(frozen=True)
class Scaler:
    mode: Literal["pause", "dry_run", "act"] = "dry_run"
    deployments: tuple[str, ...] = ()  # the scaler's list
    headroom_scope: Literal["no-outage", "all"] = "no-outage"
    add_at_load: float = 0.7
    remove_below_load: float = 0.3
    remove_after_minutes: int = 30
    actions_per_minute: int = 4
    start_timeout_minutes: int = 15
    failed_checks: int = 3  # failed checks in a row before a copy or a machine counts as failed
    first_port: int = 9000  # the scaler's copies use these ports; keep them free on the GPU machines
    last_port: int = 9099
    ssh_user: str = "tgs"
    state_dir: str = "/var/lib/tiered-gpu-serving"


@dataclass(frozen=True)
class Company:
    prometheus: Prometheus
    router: Router
    gpu_types: dict[str, GpuType]
    machines: dict[str, Machine]
    placement: Placement = field(default_factory=Placement)
    scaler: Scaler = field(default_factory=Scaler)


# --- Deployment records -----------------------------------------------------


@dataclass(frozen=True)
class Capacity:
    """Load test of one copy: what it serves within the latency SLO."""

    rps: float
    concurrent: int


@dataclass(frozen=True)
class PlannedFloor:
    copies: int
    start: datetime
    end: datetime


@dataclass(frozen=True)
class WarmUp:
    path: str
    body: dict[str, Any]


@dataclass(frozen=True)
class Deployment:
    """One team's one model. A field left out is unknown; the report lists it as missing."""

    name: str
    team: str
    model: str
    engine: Literal["vllm", "other"]
    gpu_type: str
    setup: Literal["whole_gpu", "shared_gpu", "slice", "sleep_group"]
    placed_on: tuple[str, ...]  # machine of each copy that runs today
    serving_flags: tuple[str, ...] = ()
    gpus_per_copy: int = 1
    new: bool = False  # no traffic history yet
    weights_gb: float | None = None
    gpu_memory_gb: float | None = None  # held by one copy today
    capacity: Capacity | None = None
    wake_time_s: float | None = None
    copy_start_s: float | None = None  # load reaches the limit → the new copy serves
    latency_slo_ms: float | None = None
    needs_isolation: bool | None = None
    outage_accepted: bool | None = None
    accepted_wait_s: float | None = None
    forecast_peak_rps: float | None = None
    priority: Literal[1, 2, 3] | None = None
    planned_floors: tuple[PlannedFloor, ...] = ()
    warm_up: WarmUp | None = None


@dataclass(frozen=True)
class SleepGroup:
    name: str
    machine: str
    gpu: int
    ram_gb: float  # system RAM set aside for the members' weights
    port: int  # llama-swap's port on the machine
    image: str  # the image built from sleep-group/Dockerfile
    member_cap_gb: dict[str, float]  # deployment → GPU memory cap


# --- Loading ----------------------------------------------------------------

_NAME = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?")


def load_company(path: Path) -> Company:
    company = _build(Company, _read(path), str(path))
    for name, machine in company.machines.items():
        where = f"{path}: machines.{name}"
        if machine.gpu_type not in company.gpu_types:
            raise SettingsError(f"{where}: unknown gpu_type {machine.gpu_type!r}")
        outside = [g for g in machine.scaler_gpus if not 0 <= g < machine.gpus]
        if outside:
            raise SettingsError(f"{where}: scaler_gpus {outside} are not GPUs of this machine")
    return company


def load_deployments(path: Path, company: Company) -> dict[str, Deployment]:
    entries = _read(path).get("deployments")
    if not isinstance(entries, list):
        raise SettingsError(f"{path}: needs a list named deployments")
    records: dict[str, Deployment] = {}
    for i, entry in enumerate(entries):
        record = _build(Deployment, entry, f"{path}: deployments[{i}]")
        where = f"{path}: {record.name}"
        if not _NAME.fullmatch(record.name):
            raise SettingsError(f"{where}: a name has only a-z, 0-9 and -, as it becomes a host name")
        if record.name in records:
            raise SettingsError(f"{where}: listed twice")
        if record.gpu_type not in company.gpu_types:
            raise SettingsError(f"{where}: unknown gpu_type {record.gpu_type!r}")
        unknown = set(record.placed_on) - set(company.machines)
        if unknown:
            raise SettingsError(f"{where}: unknown machines {sorted(unknown)}")
        records[record.name] = record
    unknown = set(company.scaler.deployments) - set(records)
    if unknown:
        raise SettingsError(f"{path}: the scaler's list names {sorted(unknown)}, which have no record")
    for name in company.scaler.deployments:
        _check_for_scaler(records[name], company, f"{path}: {name} is in the scaler's list")
    return records


def _check_for_scaler(record: Deployment, company: Company, where: str) -> None:
    needed = ("capacity", "copy_start_s", "forecast_peak_rps", "outage_accepted", "priority")
    missing = [name for name in needed if getattr(record, name) is None]
    if missing:
        raise SettingsError(f"{where}, so its record needs {missing}")
    if record.setup != "whole_gpu":
        raise SettingsError(f"{where}, which is for whole GPUs, but its setup is {record.setup}")
    if record.engine != "vllm":
        raise SettingsError(f"{where}; the scaler reads vLLM's metrics to see when a copy has no requests left")
    machines = [m for m in company.machines.values() if m.gpu_type == record.gpu_type]
    if not any(len(m.scaler_gpus) >= record.gpus_per_copy for m in machines):
        raise SettingsError(f"{where}, but no {record.gpu_type} machine has {record.gpus_per_copy} scaler_gpus")


def load_groups(path: Path, company: Company, deployments: dict[str, Deployment]) -> dict[str, SleepGroup]:
    entries = _read(path).get("groups")
    if not isinstance(entries, list):
        raise SettingsError(f"{path}: needs a list named groups")
    groups: dict[str, SleepGroup] = {}
    for i, entry in enumerate(entries):
        group = _build(SleepGroup, entry, f"{path}: groups[{i}]")
        where = f"{path}: {group.name}"
        if not _NAME.fullmatch(group.name) or group.name in groups:
            raise SettingsError(f"{where}: a group name is unique and has only a-z, 0-9 and -")
        if group.machine not in company.machines:
            raise SettingsError(f"{where}: unknown machine {group.machine!r}")
        unknown = set(group.member_cap_gb) - set(deployments)
        if unknown:
            raise SettingsError(f"{where}: members {sorted(unknown)} have no record")
        for other in groups.values():
            if (other.machine, other.gpu) == (group.machine, group.gpu):
                raise SettingsError(f"{where}: GPU {group.gpu} of {group.machine} belongs to {other.name}")
            if set(other.member_cap_gb) & set(group.member_cap_gb):
                raise SettingsError(f"{where}: shares a member with {other.name}")
        groups[group.name] = group
    return groups


def _read(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise SettingsError(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise SettingsError(f"{path}: must be a mapping")
    return data


def _build(kind: Any, value: Any, where: str) -> Any:
    """Convert YAML data to `kind`, refusing unknown fields and wrong types."""
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if dataclasses.is_dataclass(kind):
        if not isinstance(value, dict):
            raise SettingsError(f"{where}: must be a mapping")
        hints = typing.get_type_hints(kind)
        fields = {f.name: f for f in dataclasses.fields(kind)}
        unknown = set(value) - set(fields)
        if unknown:
            raise SettingsError(f"{where}: unknown fields {sorted(map(str, unknown))}")
        required = {
            name
            for name, f in fields.items()
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        }
        if required - set(value):
            raise SettingsError(f"{where}: missing fields {sorted(required - set(value))}")
        return kind(**{k: _build(hints[k], v, f"{where}.{k}") for k, v in value.items()})
    if origin in (types.UnionType, typing.Union):  # only `X | None` is used; an absent field stays None
        return _build(next(a for a in args if a is not types.NoneType), value, where)
    if origin is Literal:
        if value not in args:
            raise SettingsError(f"{where}: must be one of {list(args)}, not {value!r}")
        return value
    if origin is tuple:
        if not isinstance(value, list):
            raise SettingsError(f"{where}: must be a list")
        return tuple(_build(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
    if origin is dict:
        if not isinstance(value, dict):
            raise SettingsError(f"{where}: must be a mapping")
        return {str(k): v if args[1] is Any else _build(args[1], v, f"{where}.{k}") for k, v in value.items()}
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if kind is datetime and isinstance(value, datetime) and value.tzinfo is None:
        raise SettingsError(f"{where}: needs a time zone, for example 2027-01-15T19:00:00+07:00")
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise SettingsError(f"{where}: must be {kind.__name__}, not {value!r}")
    return value
