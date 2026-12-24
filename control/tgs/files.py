"""The files of each machine: one folder per machine, to copy to /etc/tiered-gpu-serving there."""

from __future__ import annotations

import hashlib
import json
import secrets
from collections import defaultdict
from pathlib import Path

import yaml

from .settings import Company, Deployment, ManagedDeployment, managed, members_of, room_gb

FOLDER = "/etc/tiered-gpu-serving"  # on each machine
SETTINGS = "/etc/tgs-gpu/tgs-gpu.json"  # where tgs-gpu reads its settings, in its container


def write_files(company: Company, deployments: dict[str, Deployment], out: Path) -> list[Path]:
    """Readable by their owner only: many have keys."""
    keys = _keys(out / "keys.json", sorted(name for name, d in deployments.items() if d.sleep_groups))
    contents = {out / "keys.json": json.dumps(keys, indent=2)}
    for address, files in machine_files(company, deployments, keys).items():
        contents |= {out / address / file: content for file, content in files.items()}
    for file in ("machine.json", "deployments/*", "routes/*", "sleep-groups/*/*"):  # of what has left the settings
        for path in set(out.glob(f"*/{file}")) - set(contents):
            path.unlink()
    for path, content in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        path.chmod(0o600)
        path.write_text(content)
    return sorted(contents)


def machine_files(
    company: Company, deployments: dict[str, Deployment], keys: dict[str, str]
) -> dict[str, dict[str, str]]:
    """By the address of the machine: file and content."""
    files: dict[str, dict[str, str]] = defaultdict(dict)
    for address, settings in helper_settings(company, deployments).items():
        files[address]["machine.json"] = _json(settings)
        for name, file in settings.get("compose_files", {}).items():
            if not deployments[name].compose_file:
                files[address][file.removeprefix(f"{FOLDER}/")] = copy_compose_file(company, deployments[name])
    for name, group in company.sleep_groups.items():
        folder = files[company.machines[group.machine].address]  # also without members, so that the last one can leave
        folder[f"sleep-groups/{name}/compose.yaml"] = _yaml(_group_compose(company, name))
        folder[f"sleep-groups/{name}/tgs-gpu.json"] = _json(_group_settings(company, name, deployments, keys))
    for instance in company.router.instances if company.router else ():
        for name, key in keys.items():
            files[instance.address][f"routes/{name}.yaml"] = _yaml(_sleeping_route(company, deployments[name], key))
    return files


def helper_settings(company: Company, deployments: dict[str, Deployment]) -> dict[str, dict]:
    """machine.json of each machine: all that tgs-machine may do there."""
    settings: dict[str, dict] = defaultdict(dict)
    own = managed(deployments)
    for machine in company.machines.values():
        kinds = {*machine.devices.values()}  # of both tiers, so that a change of the tier needs no new file here
        here = [d for d in own.values() if {d.gpu_type, f"{d.gpu_type} {d.slice}"} & kinds]
        if here:
            settings[machine.address] |= {
                "devices": {device: company.port(device) for device in machine.devices},
                "compose_files": {d.name: d.compose_file or f"{FOLDER}/deployments/{d.name}.yaml" for d in here},
            }
    for instance in company.router.instances if own else ():
        settings[instance.address] |= {
            "backends": sorted(machine.address for machine in company.machines.values() if machine.devices),
            "routes": {name: _copies_route(company, d) for name, d in own.items()},
        }
    return settings


def version(compose_file: str) -> str:
    """As tgs-machine computes it: it changes with every change of the file."""
    return hashlib.sha256(compose_file.encode()).hexdigest()[:12]


# --- GPU machines -----------------------------------------------------------


def copy_compose_file(company: Company, d: ManagedDeployment) -> str:
    """For each copy with devices of its own. tgs-machine sets the TGS_ variables."""
    settings = {"room_mb": 0, "members": [_member(d, vllm_command(d))]}
    service = _container(company, "${TGS_DEVICES}", "${TGS_PORT}") | {
        "labels": {f"tgs.{name}": f"${{TGS_{name.upper()}}}" for name in ("deployment", "version", "devices", "port")},
        "configs": [{"source": "settings", "target": SETTINGS}],
    }
    # The settings are in this file, so that a change of the flags changes its version.
    content = json.dumps(settings).replace("$", "$$")
    return _yaml({"services": {"tgs-gpu": service}, "configs": {"settings": {"content": content}}})


def _group_compose(company: Company, name: str) -> dict:
    gpu = str(company.sleep_groups[name].gpu)
    service = _container(company, gpu, str(company.port(gpu)))
    service["volumes"].append(f"{FOLDER}/sleep-groups/{name}:/etc/tgs-gpu:ro")  # a changed file reaches the container
    return {"name": f"tgs-{name}", "services": {"tgs-gpu": service}}


def _container(company: Company, devices: str, port: str) -> dict:
    return {
        "image": company.image,
        "init": True,  # reaps vLLM's engine processes
        "restart": "unless-stopped",
        "stop_grace_period": "40s",  # requests in progress have 30 s to end
        "shm_size": "8gb",
        "runtime": "nvidia",
        "environment": {"NVIDIA_VISIBLE_DEVICES": devices},
        "env_file": [{"path": f"{FOLDER}/.env", "required": False}],  # HF_TOKEN, for private or licensed models
        "ports": [f"{port}:8080"],
        "volumes": [f"{company.model_cache}:/root/.cache/huggingface"],
    }


def _group_settings(company: Company, name: str, deployments: dict[str, Deployment], keys: dict[str, str]) -> dict:
    gpu_memory = company.gpu_types[company.machines[company.sleep_groups[name].machine].gpu_type].memory_gb
    members = [
        _member(d, vllm_command(d, gpu_memory))
        | {"key": keys[d.name], "memory_mb": round(d.awake_memory_gb * 1000), "wait_s": d.accepted_wait_s}
        for d in members_of(name, deployments)
    ]
    return {"room_mb": round(room_gb(company, name, deployments) * 1000), "members": members}


def _member(d: Deployment, command: list[str]) -> dict:
    """What machines/gpu/main.go reads as MemberConfig."""
    warm_up = {"path": d.warm_up.path, "body": d.warm_up.body | {"model": d.name}}
    return {"name": d.name, "command": command, "warm_up": warm_up}


def vllm_command(d: Deployment, shared_gpu_memory_gb: float | None = None) -> list[str]:
    """The server answers to the deployment's name, which its metrics show, and to the names that clients send today:
    those in serving_flags, or else the model's.

    In a sleep group, the size of the KV cache is given. Without it, vLLM derives the size from the free memory of the
    whole GPU, which changes when another member wakes or goes to sleep during the load."""
    option = "--served-model-name"
    flags, names = [], [d.model]
    for flag in d.serving_flags:
        flags += flag.split("=", 1) if flag.startswith((f"{option}=", "--api-key=")) else [flag]
    if option in flags:
        start = flags.index(option)
        end = next((i for i in range(start + 1, len(flags)) if flags[i].startswith("--")), len(flags))
        names = flags[start + 1 : end]
        del flags[start:end]
    command = ["vllm", "serve", d.model, option, *dict.fromkeys([d.name, *names]), *flags]
    if shared_gpu_memory_gb is None:
        return command
    return [
        *command, "--enable-sleep-mode",
        "--gpu-memory-utilization", f"{d.awake_memory_gb / shared_gpu_memory_gb:.4f}",
        "--kv-cache-memory-bytes", str(round((d.awake_memory_gb - d.weights_gb) * 1e9)),
    ]  # fmt: skip


# --- Routers ----------------------------------------------------------------
# Only /v1/ passes: vLLM's sleep calls stay unreachable. Traefik watches `routes`.

FAILED = ["500", "502-504"]  # another copy may answer. 429 from a sleep group: the request has waited long enough


def sleeping_balancers(d: Deployment) -> list[str]:
    """The Traefik services of its copies in sleep groups. Their health says whether a copy can answer."""
    names = ["1", "2"] if len(d.sleep_groups) == 2 else ["sleeping"]
    return [f"{d.name}-{name}" for name in names[: len(d.sleep_groups)]]


def _sleeping_route(company: Company, d: Deployment, key: str) -> dict:
    """The route to the copies in sleep groups.

    <name>-1, <name>-2   the main copy and the second copy
    <name>-1-if-free     the main copy, unless a busy model would have to pause for the request
    <name>-sleeping      asks <name>-1-if-free, then <name>-2, then <name>-1. Without a second copy: the main copy
    """
    name, services = d.name, {}
    for service, group_name in zip(sleeping_balancers(d), d.sleep_groups, strict=True):
        group = company.sleep_groups[group_name]
        url = f"http://{company.machines[group.machine].address}:{company.port(str(group.gpu))}"
        services[service] = _balancer([url], f"/health/{name}")
    middlewares = {f"{name}-key": _header("X-Sleep-Group-Key", key)}
    if len(d.sleep_groups) == 2:
        middlewares[f"{name}-if-free"] = _header("X-Tgs-If-Free", "yes")
        services[f"{name}-1-if-free"] = services[f"{name}-1"] | {"middlewares": [f"{name}-if-free"]}
        services[f"{name}-2-then-1"] = _failover(company, f"{name}-2", f"{name}-1", FAILED)
        services[f"{name}-sleeping"] = _failover(company, f"{name}-1-if-free", f"{name}-2-then-1", FAILED)
    router = {"rule": _rule(company, d), "service": f"{name}-sleeping", "middlewares": [f"{name}-key"]}
    return {"http": {"routers": {f"{name}-sleeping": router}, "middlewares": middlewares, "services": services}}


def _copies_route(company: Company, d: ManagedDeployment) -> dict:
    """The route to the copies with devices of their own. tgs-machine fills in their URLs and the limit.

    With a sleeping copy, that one takes what they cannot: requests above the limit too. Without one, a request that
    failed goes to another copy after a second, and one above the limit gets 429.
    """
    name = d.name
    limit = {"inFlightReq": {"amount": 1, "sourceCriterion": {"requestHost": True}}}
    copies = _balancer([], "/health") | {"middlewares": [f"{name}-limit"]}
    copies["loadBalancer"]["strategy"] = "p2c"
    router = {"rule": _rule(company, d), "priority": 1000, "service": f"{name}-copies"}  # before the route above
    middlewares, services = {f"{name}-limit": limit}, {f"{name}-copies": copies}
    if d.sleep_groups:
        services[f"{name}-first"] = _failover(company, f"{name}-copies", f"{name}-sleeping", ["429", *FAILED])
        router |= {"service": f"{name}-first", "middlewares": [f"{name}-key"]}
    else:
        middlewares[f"{name}-again"] = {
            "retry": {
                "attempts": 3,
                "initialInterval": "1s",  # by then, the health check has found the failed copy
                "status": FAILED,
                "retryNonIdempotentMethod": True,
                "maxRequestBodyBytes": company.router.max_body_mb * 1_000_000,
            }
        }
        router["middlewares"] = [f"{name}-again"]
    return {"http": {"routers": {f"{name}-copies": router}, "middlewares": middlewares, "services": services}}


def _rule(company: Company, d: Deployment) -> str:
    return f"Host(`{d.name}.{company.router.domain}`) && PathPrefix(`/v1/`)"


def _header(name: str, value: str) -> dict:
    return {"headers": {"customRequestHeaders": {name: value}}}


def _balancer(urls: list[str], health: str) -> dict:
    check = {"path": health, "interval": "1s", "timeout": "3s"}
    return {"loadBalancer": {"servers": [{"url": url} for url in urls], "healthCheck": check}}


def _failover(company: Company, service: str, fallback: str, status: list[str]) -> dict:
    errors = {"status": status, "maxRequestBodyBytes": company.router.max_body_mb * 1_000_000}
    return {"failover": {"service": service, "fallback": fallback, "errors": errors}}


def _keys(path: Path, names: list[str]) -> dict[str, str]:
    """One key per deployment, the same in both of its groups. A key stays when the files are written again."""
    known = json.loads(path.read_text()) if path.exists() else {}
    return {name: known.get(name) or f"sk-{secrets.token_hex(24)}" for name in names}


def _json(data: dict) -> str:
    return json.dumps(data, indent=2) + "\n"


def _yaml(data: dict) -> str:
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, width=1000)


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: object) -> bool:
        """A value used twice is written twice: people read these files."""
        return True
