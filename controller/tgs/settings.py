"""Company settings and deployment records: read from YAML, checked once, here."""

from __future__ import annotations

import dataclasses
import re
import types
import typing
from dataclasses import dataclass, field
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
    address: str  # host name or IP that the control machine and the routers reach
    gpu_type: str
    gpus: int
    dedicated_gpus: tuple[int, ...] = ()  # the only whole GPUs that `tgs` may use
    warm_slices: dict[int, tuple[str, ...]] = field(default_factory=dict)  # by GPU: its slices, as nvidia-smi -L lists

    @property
    def devices(self) -> dict[str, str]:
        """What `tgs` may give to a copy, and its kind: whole GPUs such as "4", and slices such as "6:0"."""
        gpus = {str(gpu): device_kind(self.gpu_type) for gpu in self.dedicated_gpus}
        slices = {
            f"{gpu}:{i}": device_kind(self.gpu_type, profile)
            for gpu, profiles in self.warm_slices.items()
            for i, profile in enumerate(profiles)
        }
        return gpus | slices


def device_kind(gpu_type: str, profile: str | None = None) -> str:
    """Of a whole GPU, or of a slice with this MIG profile."""
    return f"{gpu_type} {profile}" if profile else gpu_type


@dataclass(frozen=True)
class SleepGroup:
    """One GPU whose members take turns."""

    machine: str
    gpu: int
    ram_gb: float  # system RAM set aside for the members


@dataclass(frozen=True)
class Queries:
    """PromQL, for the names that vLLM and NVIDIA's DCGM exporter use. The first four return one series per deployment,
    the last two one per GPU."""

    requests_per_second: str = "sum by (model_name) (rate(vllm:request_success_total[1m]))"
    requests_in_progress: str = "sum by (model_name) (vllm:num_requests_running + vllm:num_requests_waiting)"
    # Of a request inside a copy, before it runs: those that wait, divided by those that end per second.
    wait_in_copy_s: str = (
        "sum by (model_name) (avg_over_time(vllm:num_requests_waiting[1m]))"
        " / sum by (model_name) (rate(vllm:request_success_total[1m]))"
    )
    copies: str = "count by (model_name) (vllm:num_requests_running)"  # that run, the sleeping ones too
    gpu_utilization: str = "avg by (Hostname, gpu) (DCGM_FI_DEV_GPU_UTIL) / 100"  # 0 to 1
    gpu_memory_used_gb: str = "avg by (Hostname, gpu) (DCGM_FI_DEV_FB_USED) / 1024"


@dataclass(frozen=True)
class Prometheus:
    url: str  # also a gateway or Grafana's data source proxy
    token_file: str | None = None  # holds the bearer token, where Prometheus asks for one
    queries: Queries = Queries()
    deployment_label: str = "model_name"  # these three are the labels that the queries return
    machine_label: str = "Hostname"
    gpu_label: str = "gpu"


@dataclass(frozen=True)
class RouterInstance:
    address: str  # machine reached over SSH, where the routes are written
    api_url: str  # Traefik API, read to confirm that a change arrived


@dataclass(frozen=True)
class Router:
    domain: str  # a deployment's host name is <deployment>.<domain>
    instances: tuple[RouterInstance, ...]
    max_body_mb: int = 32  # of a request: the router keeps the body until the answer starts, to ask another copy


@dataclass(frozen=True)
class Placement:
    """Starting values of the tier and floor rules."""

    history_days: int = 7  # a deployment is new until so much is measured. 0: none is, and the past sets no floor
    idle_after_minutes: int = 10
    idle_share: float = 0.5
    slice_weights_share: float = 0.5  # of a slice, that the weights may fill: the rest is for the KV cache
    sleeping_memory_gb: float = 2.0  # GPU memory that a vLLM server keeps while it sleeps
    server_ram_gb: float = 10.0  # system RAM of a vLLM server, on top of the weights
    copy_gb_per_s: float = 20.0  # between RAM and GPU; docs/install.md says how to measure it


@dataclass(frozen=True)
class Scaler:
    mode: Literal["pause", "dry_run", "act"] = "dry_run"
    headroom_scope: Literal["no-outage", "all"] = "no-outage"
    add_at_load: float = 0.7
    add_at_wait: float = 0.3  # or when requests wait inside the copies for this share of the accepted wait
    load_after_removal: float = 0.6  # a copy leaves when the others would have had at most this load
    remove_after_minutes: int = 30  # in each of so many minutes
    actions_per_minute: int = 4
    start_timeout_minutes: int = 15  # until a new copy or a sleeping model answers
    failed_after_minutes: int = 3  # without an answer, a copy or a machine counts as failed
    ssh_user: str = "tgs"


@dataclass(frozen=True)
class Company:
    prometheus: Prometheus
    gpu_types: dict[str, GpuType]
    machines: dict[str, Machine]
    router: Router | None = None  # needed as soon as `tgs` starts a copy or writes a sleep group
    sleep_groups: dict[str, SleepGroup] = field(default_factory=dict)
    image: str = "tgs-gpu:v1"  # built from gpu-proxy/Dockerfile
    model_cache: str = "/srv/hf-cache"  # Hugging Face cache on each GPU machine
    first_port: int = 9000  # GPU 0 listens here, GPU 3 on 9030, slice 1 of GPU 6 on 9061
    max_restart_limit_s: float = 300  # that a record may ask for
    placement: Placement = field(default_factory=Placement)
    scaler: Scaler = field(default_factory=Scaler)

    @property
    def memory_gb(self) -> dict[str, float]:
        """Of each kind of device, as in Machine.devices."""
        return {
            device_kind(name, profile): memory_gb
            for name, gpu in self.gpu_types.items()
            for profile, memory_gb in [(None, gpu.memory_gb), *((s.profile, s.memory_gb) for s in gpu.slices)]
        }

    def places(self, d: Deployment) -> int:
        """How many copies of it the devices hold that `tgs` may use, if nothing else ran."""
        return sum(list(m.devices.values()).count(d.device_kind) // d.gpus_per_copy for m in self.machines.values())

    def port(self, device: str) -> int:
        gpu, _, piece = device.partition(":")
        return self.first_port + 10 * int(gpu) + int(piece or 0)

    def url(self, machine: str, device: str) -> str:
        """Where the server on this device answers."""
        return f"http://{self.machines[machine].address}:{self.port(device)}"

    def gpu_memory_gb(self, group: str) -> float:
        """Of the sleep group's GPU."""
        return self.gpu_types[self.machines[self.sleep_groups[group].machine].gpu_type].memory_gb


# --- Deployment records -----------------------------------------------------


@dataclass(frozen=True)
class WarmUp:
    path: str
    body: dict[str, Any]


Tier = Literal["dedicated", "warm_slice", "sleep_group"]


@dataclass(frozen=True, kw_only=True)
class Deployment:
    """One team's one model. A field left out is unknown; the report lists it as missing."""

    name: str
    team: str
    model: str
    engine: Literal["vllm", "other"]
    gpu_type: str
    tier: Tier | None = None  # None: the report measures it, and nothing else touches it
    slice: str | None = None  # MIG profile, for a warm slice
    copies: int | Literal["auto"] | None = None  # with devices of their own. None: `tgs` starts none
    sleep_groups: tuple[str, ...] = ()  # where it sleeps: the main copy, then the second copy
    awake_memory_gb: float | None = None  # in a sleep group: weights and KV cache
    compose_file: str | None = None  # the team's own, on the GPU machines, in place of the one that `tgs` writes
    serving_flags: tuple[str, ...] = ()
    gpus_per_copy: int = 1
    weights_gb: float | None = None
    gpu_memory_gb: float | None = None  # held by one copy that its team starts on a shared GPU
    average_rps: float | None = None  # the average traffic: one copy is large enough for it
    peak_to_average: float | None = None  # how many times the average the peak is: so many copies are planned
    prometheus_name: str | None = None  # of a server that its team starts, when Prometheus does not call it `name`
    copy_start_s: float = 180.0  # from the start of a copy until it serves. Only the replay uses it
    may_share: bool = False  # a GPU with models of other teams, while it is mostly idle
    outage_accepted: bool | None = None
    accepted_wait_s: float = 10.0  # for a wake, or inside a full copy, before the request is refused
    restart_limit_s: float = 60.0  # for the answers in progress, when a copy has to stop
    priority: Literal[1, 2, 3] = 2
    warm_up: WarmUp = WarmUp("/v1/completions", {"prompt": "warm up", "max_tokens": 1})

    @property
    def device_kind(self) -> str:
        """As in Machine.devices."""
        return device_kind(self.gpu_type, self.slice if self.tier == "warm_slice" else None)

    @property
    def metrics_label(self) -> str:
        """Its value of Prometheus.deployment_label."""
        return self.prometheus_name or self.name

    def has_main_copy_in(self, group: str) -> bool:
        """The router asks its copy in this sleep group before any other."""
        return self.tier == "sleep_group" and self.sleep_groups[0] == group


@dataclass(frozen=True, kw_only=True)
class ManagedDeployment(Deployment):
    """`tgs` starts and stops its copies. What that needs is never unknown."""

    engine: Literal["vllm"]  # its metrics show when a copy has no requests left
    tier: Tier = field()  # field() takes away the default that Deployment gives
    copies: int | Literal["auto"] = field()
    outage_accepted: bool = field()


@dataclass(frozen=True, kw_only=True)
class ScaledDeployment(ManagedDeployment):
    """The scaler sets the number of its copies."""

    copies: Literal["auto"] = field()
    average_rps: float = field()
    peak_to_average: float = field()


def managed(deployments: dict[str, Deployment]) -> dict[str, ManagedDeployment]:
    return {name: d for name, d in deployments.items() if isinstance(d, ManagedDeployment)}


def scaled(deployments: dict[str, Deployment]) -> dict[str, ScaledDeployment]:
    return {name: d for name, d in deployments.items() if isinstance(d, ScaledDeployment)}


def members_of(group: str, deployments: dict[str, Deployment]) -> list[Deployment]:
    return [d for d in deployments.values() if group in d.sleep_groups]


def room_gb(company: Company, group: str, deployments: dict[str, Deployment]) -> float:
    """GPU memory for awake members: what all members hold while asleep is not available."""
    asleep = len(members_of(group, deployments)) * company.placement.sleeping_memory_gb
    return company.gpu_memory_gb(group) - asleep


# --- Loading ----------------------------------------------------------------

MIN_KEY_LENGTH = 16
_NAME = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?")


def load_company(path: Path) -> Company:
    company = _build(Company, _read(path), str(path))
    _refuse_twice([m.address for m in company.machines.values()], f"{path}: machines")
    _refuse_twice([r.address for r in company.router.instances] if company.router else [], f"{path}: router.instances")
    owners: dict[tuple[str, int], str] = {}  # of each GPU
    for name, machine in company.machines.items():
        where = f"{path}: machines.{name}"
        if machine.gpu_type not in company.gpu_types:
            raise SettingsError(f"{where}: unknown gpu_type {machine.gpu_type!r}")
        for gpu in machine.dedicated_gpus:
            _claim(owners, name, gpu, machine, f"{where}.dedicated_gpus")
        for gpu, profiles in machine.warm_slices.items():
            _claim(owners, name, gpu, machine, f"{where}.warm_slices")
            if unknown := set(profiles) - {s.profile for s in company.gpu_types[machine.gpu_type].slices}:
                raise SettingsError(f"{where}.warm_slices: {sorted(unknown)} not in the slices of {machine.gpu_type}")
    for name, group in company.sleep_groups.items():
        where = f"{path}: sleep_groups.{name}"
        if not _NAME.fullmatch(name):
            raise SettingsError(f"{where}: a name has only a-z, 0-9 and -")
        if group.machine not in company.machines:
            raise SettingsError(f"{where}: unknown machine {group.machine!r}")
        _claim(owners, group.machine, group.gpu, company.machines[group.machine], where)
    rule = company.scaler
    if not 0 < rule.load_after_removal < rule.add_at_load < 1:  # else the copies left would call for another one
        raise SettingsError(f"{path}: scaler: load_after_removal must be under add_at_load, both between 0 and 1")
    return company


def _refuse_twice(addresses: list[str], where: str) -> None:
    if twice := {a for a in addresses if addresses.count(a) > 1}:
        raise SettingsError(f"{where}: {sorted(twice)} is the address of two of them")


def _claim(owners: dict[tuple[str, int], str], name: str, gpu: int, machine: Machine, where: str) -> None:
    """A GPU has one owner."""
    if not 0 <= gpu < machine.gpus:
        raise SettingsError(f"{where}: {name} has no such GPU")
    if (name, gpu) in owners:
        raise SettingsError(f"{where}: GPU {gpu} of {name} is also in {owners[name, gpu].split(': ')[-1]}")
    owners[name, gpu] = where


def load_deployments(path: Path, company: Company) -> dict[str, Deployment]:
    entries = _read(path).get("deployments")
    if not isinstance(entries, list):
        raise SettingsError(f"{path}: needs a list named deployments")
    records: dict[str, Deployment] = {}
    names: dict[str, str] = {}  # by what Prometheus calls it
    for i, entry in enumerate(entries):
        name, copies = (entry.get("name"), entry.get("copies")) if isinstance(entry, dict) else (None, None)
        where = f"{path}: {name or f'deployments[{i}]'}"
        kind = Deployment if copies is None else ScaledDeployment if copies == "auto" else ManagedDeployment
        record = _build(kind, entry, where)
        if record.name in records:
            raise SettingsError(f"{where}: listed twice")
        if (other := names.setdefault(record.metrics_label, record.name)) != record.name:
            raise SettingsError(
                f"{where}: Prometheus calls {other} {record.metrics_label!r} too: see `prometheus_name`"
            )
        _check_record(record, company, where)
        records[record.name] = record
    for group in company.sleep_groups:
        _check_group(group, company, records, f"{path}: sleep group {group}")
    return records


def load_keys(path: Path) -> dict[str, tuple[str, ...]]:
    """By deployment, the keys that its clients may send. A person may change this file."""
    keys = _build(dict[str, tuple[str, ...]], _read(path), str(path))
    every = [key for values in keys.values() for key in values]
    if any(len(key) < MIN_KEY_LENGTH for key in every):
        raise SettingsError(f"{path}: a key has at least {MIN_KEY_LENGTH} characters")
    if len(set(every)) < len(every):  # a sleep group finds the deployment by the key
        raise SettingsError(f"{path}: a key is for one deployment only")
    return keys


def _check_record(d: Deployment, company: Company, where: str) -> None:
    if not _NAME.fullmatch(d.name):
        raise SettingsError(f"{where}: a name has only a-z, 0-9 and -, as it becomes a host name")
    if d.gpu_type not in company.gpu_types:
        raise SettingsError(f"{where}: unknown gpu_type {d.gpu_type!r}")
    if d.gpus_per_copy < 1 or d.average_rps == 0:
        raise SettingsError(f"{where}: gpus_per_copy and average_rps must be above 0")
    if d.peak_to_average is not None and d.peak_to_average < 1:
        raise SettingsError(f"{where}: peak_to_average must be at least 1: a peak is not under the average")
    if d.accepted_wait_s < 1:
        raise SettingsError(f"{where}: accepted_wait_s must be at least 1")
    if d.restart_limit_s > company.max_restart_limit_s:
        raise SettingsError(f"{where}: restart_limit_s is above max_restart_limit_s, {company.max_restart_limit_s:g}")
    if d.tier == "warm_slice" and (d.slice is None or d.gpus_per_copy != 1):
        raise SettingsError(f"{where}: a warm_slice needs `slice`, and a copy has only one")
    if d.tier == "sleep_group" and not d.sleep_groups:
        raise SettingsError(f"{where}: the tier sleep_group needs `sleep_groups`")
    if d.device_kind not in company.memory_gb:
        raise SettingsError(f"{where}: {d.device_kind} is not in the slices of its gpu_type")
    if d.weights_gb and d.weights_gb >= (memory_gb := company.memory_gb[d.device_kind] * d.gpus_per_copy):
        raise SettingsError(f"{where}: weights_gb, {d.weights_gb:g}, do not fit the {memory_gb:g} GB of one copy")
    if d.compose_file and d.tier not in (None, "dedicated"):
        raise SettingsError(f"{where}: a deployment with its own compose_file can only be dedicated")
    if (d.sleep_groups or isinstance(d, ManagedDeployment)) and company.router is None:
        raise SettingsError(f"{where}: `copies` and `sleep_groups` need the router's settings in company.yaml")
    if isinstance(d, ManagedDeployment):
        if not company.places(d):
            raise SettingsError(f"{where}: no machine gives `tgs` {d.gpus_per_copy} x {d.device_kind}")
        if d.copies != "auto" and d.copies < (1 if d.outage_accepted else 2):
            raise SettingsError(f"{where}: `copies` must be at least 1, and 2 when no outage is accepted")
    if d.sleep_groups or isinstance(d, ManagedDeployment):
        if d.prometheus_name:
            raise SettingsError(
                f"{where}: remove prometheus_name: Prometheus calls a copy that `tgs` starts by its `name`"
            )
        if "--disable-log-stats" in d.serving_flags:
            raise SettingsError(f"{where}: must not use --disable-log-stats: its metrics show that it works")
        if any(flag.split("=")[0] == "--api-key" for flag in d.serving_flags):
            raise SettingsError(f"{where}: must not use --api-key: its keys are in keys.json, see `tgs files`")
        if joined := [f for f in d.serving_flags if f.startswith("--") and " " in f.split("=")[0]]:
            raise SettingsError(f"{where}: serving_flags: write a flag and its value as two entries: {joined}")
    if d.sleep_groups:
        _check_sleeper(d, company, where)


def _check_sleeper(d: Deployment, company: Company, where: str) -> None:
    if unknown := set(d.sleep_groups) - set(company.sleep_groups):
        raise SettingsError(f"{where}: unknown sleep_groups {sorted(unknown)}")
    machines = [company.sleep_groups[group].machine for group in d.sleep_groups]
    if len(machines) > 2 or len(set(machines)) < len(machines):
        raise SettingsError(f"{where}: sleep_groups takes a main copy and a second copy, on two machines")
    if not d.may_share or d.engine != "vllm" or d.gpus_per_copy != 1:
        raise SettingsError(f"{where}: a sleep group is for vLLM on one GPU, and needs `may_share: true` from its team")
    if d.tier == "sleep_group" and d.outage_accepted is False and len(machines) < 2:
        raise SettingsError(f"{where}: accepts no outage, so sleep_groups needs a second copy")
    if d.weights_gb is None or d.awake_memory_gb is None:
        raise SettingsError(f"{where}: a sleep group needs weights_gb and awake_memory_gb")


def _check_group(name: str, company: Company, deployments: dict[str, Deployment], where: str) -> None:
    """Every member can be awake alone, and all of them fit the RAM set aside."""
    members, room = members_of(name, deployments), room_gb(company, name, deployments)
    for d in members:
        if not d.weights_gb < d.awake_memory_gb <= room:
            raise SettingsError(
                f"{where}: awake_memory_gb of {d.name}, {d.awake_memory_gb:g}, must exceed its weights "
                f"and fit the room of {room:g} GB"
            )
    needed_gb = sum(d.weights_gb + company.placement.server_ram_gb for d in members)
    if needed_gb > company.sleep_groups[name].ram_gb:
        ram_gb = company.sleep_groups[name].ram_gb
        raise SettingsError(f"{where}: the members need {needed_gb:g} GB of RAM, ram_gb is {ram_gb:g}")


def _key(kind: type, key: Any, where: str) -> Any:
    """YAML reads an unquoted name such as 7 as a number."""
    return str(key) if kind is str else _build(kind, key, f"{where}: {key}")


class _Loader(yaml.SafeLoader):
    """YAML itself keeps the last of two equal keys, and says nothing."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = [key.value for key, _ in node.value]
        for i, (key, _) in enumerate(node.value):
            if key.value in keys[:i]:
                raise yaml.YAMLError(f"line {key.start_mark.line + 1}: {key.value} is there twice")
        return super().construct_mapping(node, deep)


def _read(path: Path) -> dict[str, Any]:
    try:
        data = yaml.load(path.read_text(), _Loader)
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
    if origin in (types.UnionType, typing.Union):  # an absent field stays None, so None is never a value
        kinds = [a for a in args if a is not types.NoneType]
        if len(kinds) == 1:
            return _build(kinds[0], value, where)
        return _build(kinds[1] if isinstance(value, str) else kinds[0], value, where)  # a number, or a word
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
        return {_key(args[0], k, where): _build(args[1], v, f"{where}.{k}") for k, v in value.items()}
    if kind is Any:
        return value
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise SettingsError(f"{where}: must be {kind.__name__}, not {value!r}")
    if isinstance(value, (int, float)) and value < 0:
        raise SettingsError(f"{where}: must not be negative")
    return value
