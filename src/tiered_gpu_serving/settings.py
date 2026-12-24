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
    slices: tuple[Slice, ...] = ()  # slice sizes of the MIG layout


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
    url: str  # also a gateway or Grafana's data source proxy
    queries: Queries
    token_file: str | None = None  # holds the bearer token, where Prometheus asks for one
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
    sleeping_memory_gb: float = 2.0  # GPU memory of a sleeping vLLM server
    server_ram_gb: float = 10.0  # system RAM of a vLLM server, on top of the weights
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
    ssh_user: str = "tgs"
    state_dir: str = "/var/lib/tiered-gpu-serving"


@dataclass(frozen=True)
class Company:
    prometheus: Prometheus
    gpu_types: dict[str, GpuType]
    machines: dict[str, Machine]
    router: Router | None = None  # needed for sleep groups and the scaler
    placement: Placement = field(default_factory=Placement)
    scaler: Scaler = field(default_factory=Scaler)


# --- Deployment records -----------------------------------------------------


@dataclass(frozen=True)
class Capacity:
    """Load test of one copy: what it serves within the latency that its users accept."""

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


@dataclass(frozen=True, kw_only=True)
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
    needs_isolation: bool | None = None
    outage_accepted: bool | None = None
    accepted_wait_s: float | None = None
    forecast_peak_rps: float | None = None
    priority: Literal[1, 2, 3] | None = None
    planned_floors: tuple[PlannedFloor, ...] = ()
    warm_up: WarmUp | None = None


@dataclass(frozen=True, kw_only=True)
class ScaledDeployment(Deployment):
    """A deployment in the scaler's list: what the scaler reads is never unknown."""

    engine: Literal["vllm"]  # its metrics show when a copy has no requests left
    setup: Literal["whole_gpu"]
    capacity: Capacity = field()  # field() takes away the default that Deployment gives
    copy_start_s: float = field()
    outage_accepted: bool = field()
    forecast_peak_rps: float = field()
    priority: Literal[1, 2, 3] = field()


@dataclass(frozen=True)
class SleepGroup:
    name: str
    machine: str
    gpu: int
    ram_gb: float  # system RAM set aside for the members
    port: int  # llama-swap's port on the machine
    metrics_port: int  # Prometheus scrapes all members here
    image: str  # the image built from sleep-group/Dockerfile
    member_cap_gb: dict[str, float]  # deployment → GPU memory cap
    clients_send_key: tuple[str, ...] = ()  # members that refuse a request without their key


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
    rule = company.scaler
    if not 0 < 2 * rule.remove_below_load <= rule.add_at_load < 1:  # else the last copy left would call for a second
        raise SettingsError(f"{path}: scaler: remove_below_load must be at most half of add_at_load, both 0 to 1")
    if rule.deployments and company.router is None:
        raise SettingsError(f"{path}: the scaler needs the router's settings")
    return company


def load_deployments(path: Path, company: Company) -> dict[str, Deployment]:
    entries = _read(path).get("deployments")
    if not isinstance(entries, list):
        raise SettingsError(f"{path}: needs a list named deployments")
    records: dict[str, Deployment] = {}
    for i, entry in enumerate(entries):
        name = entry.get("name") if isinstance(entry, dict) else None
        listed = name in company.scaler.deployments
        where = f"{path}: {name or f'deployments[{i}]'}{' (in the scaler list)' if listed else ''}"
        record = _build(ScaledDeployment if listed else Deployment, entry, where)
        if not _NAME.fullmatch(record.name):
            raise SettingsError(f"{where}: a name has only a-z, 0-9 and -, as it becomes a host name")
        if record.name in records:
            raise SettingsError(f"{where}: listed twice")
        if record.gpu_type not in company.gpu_types:
            raise SettingsError(f"{where}: unknown gpu_type {record.gpu_type!r}")
        if record.gpus_per_copy < 1 or (record.capacity and 0 in (record.capacity.rps, record.capacity.concurrent)):
            raise SettingsError(f"{where}: gpus_per_copy and capacity must be above 0")
        machines = [m for m in company.machines.values() if m.gpu_type == record.gpu_type]
        if listed and not any(len(m.scaler_gpus) >= record.gpus_per_copy for m in machines):
            raise SettingsError(f"{where}: no {record.gpu_type} machine has {record.gpus_per_copy} scaler_gpus")
        unknown = set(record.placed_on) - set(company.machines)
        if unknown:
            raise SettingsError(f"{where}: unknown machines {sorted(unknown)}")
        records[record.name] = record
    unknown = set(company.scaler.deployments) - set(records)
    if unknown:
        raise SettingsError(f"{path}: the scaler's list names {sorted(unknown)}, which have no record")
    return records


def scaled(deployments: dict[str, Deployment]) -> dict[str, ScaledDeployment]:
    return {name: d for name, d in deployments.items() if isinstance(d, ScaledDeployment)}


def load_groups(path: Path, company: Company, deployments: dict[str, Deployment]) -> dict[str, SleepGroup]:
    entries = _read(path).get("groups")
    if not isinstance(entries, list):
        raise SettingsError(f"{path}: needs a list named groups")
    if company.router is None:
        raise SettingsError(f"{path}: sleep groups need the router's settings in company.yaml")
    groups: dict[str, SleepGroup] = {}
    for i, entry in enumerate(entries):
        group = _build(SleepGroup, entry, f"{path}: groups[{i}]")
        where = f"{path}: {group.name}"
        if not _NAME.fullmatch(group.name) or group.name in groups:
            raise SettingsError(f"{where}: a group name is unique and has only a-z, 0-9 and -")
        for other in groups.values():
            if (other.machine, other.gpu) == (group.machine, group.gpu):
                raise SettingsError(f"{where}: GPU {group.gpu} of {group.machine} belongs to {other.name}")
            if set(other.member_cap_gb) & set(group.member_cap_gb):
                raise SettingsError(f"{where}: shares a member with {other.name}")
        _check_group(group, company, deployments, where)
        groups[group.name] = group
    return groups


def _check_group(group: SleepGroup, company: Company, deployments: dict[str, Deployment], where: str) -> None:
    """Every member can be awake alone, and all of them fit the RAM set aside."""
    machine = company.machines.get(group.machine)
    if machine is None or not 0 <= group.gpu < machine.gpus:
        raise SettingsError(f"{where}: there is no GPU {group.gpu} on a machine {group.machine!r}")
    if group.gpu in machine.scaler_gpus:
        raise SettingsError(f"{where}: GPU {group.gpu} of {group.machine} is in scaler_gpus; one owner per GPU")
    pool, needed_gb = pool_gb(company, group), 0.0
    for name, cap in group.member_cap_gb.items():
        member = deployments.get(name)
        if member is None:
            raise SettingsError(f"{where}: {name} has no record")
        if member.engine != "vllm" or member.gpus_per_copy != 1:
            raise SettingsError(f"{where}: {name} must run on vLLM and on one GPU")
        if member.weights_gb is None or member.warm_up is None:
            raise SettingsError(f"{where}: the record of {name} needs weights_gb and warm_up")
        if not member.weights_gb < cap <= pool:
            raise SettingsError(
                f"{where}: the cap of {name}, {cap:g} GB, must exceed its weights and fit the pool of {pool:g} GB"
            )
        needed_gb += member.weights_gb + company.placement.server_ram_gb
    unknown = set(group.clients_send_key) - set(group.member_cap_gb)
    if unknown:
        raise SettingsError(f"{where}: clients_send_key names {sorted(unknown)}, which are not members")
    if needed_gb > group.ram_gb:
        raise SettingsError(f"{where}: the members need {needed_gb:g} GB of RAM, ram_gb is {group.ram_gb:g}")


def pool_gb(company: Company, group: SleepGroup) -> float:
    """GPU memory for awake members: what all members hold while asleep is not available."""
    memory = company.gpu_types[company.machines[group.machine].gpu_type].memory_gb
    return memory - len(group.member_cap_gb) * company.placement.sleeping_memory_gb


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
        value = float(value)
    if kind is datetime and isinstance(value, datetime) and value.tzinfo is None:
        raise SettingsError(f"{where}: needs a time zone, for example 2027-01-15T19:00:00+07:00")
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise SettingsError(f"{where}: must be {kind.__name__}, not {value!r}")
    if isinstance(value, (int, float)) and value < 0:
        raise SettingsError(f"{where}: must not be negative")
    return value
