"""The files of each machine: one folder per machine, to copy to /etc/tiered-gpu-serving there."""

from __future__ import annotations

import hashlib
import json
import secrets
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import yaml

from ..connections import routes
from ..settings import Company, Deployment, ManagedDeployment, device_kind, load_keys, managed, members_of, room_gb

FOLDER = "/etc/tiered-gpu-serving"  # on each machine
# In the container, tgs-gpu reads its files here and listens on this port: the defaults in gpu-proxy/main.go.
SETTINGS = Path("/etc/tgs-gpu/tgs-gpu.json")
KEYS = Path("/etc/tgs-keys/keys.json")
PORT = 8080
Keys = dict[str, tuple[str, ...]]  # by deployment: each of them opens it


def write_files(company: Company, deployments: dict[str, Deployment], out: Path) -> list[Path]:
    """Readable by their owner only: the keys of the clients are in keys.json, and stay on this machine."""
    keys = _keys(out / "keys.json", deployments)
    contents = {out / "keys.json": json.dumps(keys, indent=2)}
    for address, files in machine_files(company, deployments, keys).items():
        contents |= {out / address / file: content for file, content in files.items()}
    # Of what has left the settings:
    for file in ("machine.json", "keys/*", "deployments/*", "routes/*", "sleep-groups/*/*"):
        for path in set(out.glob(f"*/{file}")) - set(contents):
            path.unlink()
    for path, content in contents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        path.chmod(0o600)
        path.write_text(content)
    return sorted(contents)


def machine_files(company: Company, deployments: dict[str, Deployment], keys: Keys) -> dict[str, dict[str, str]]:
    """By the address of the machine: file and content."""
    files: dict[str, dict[str, str]] = defaultdict(dict)
    hashes = {name: [hashlib.sha256(key.encode()).hexdigest() for key in values] for name, values in keys.items()}
    with_a_group = {group.machine for group in company.sleep_groups.values()}
    for name, machine in company.machines.items():
        if machine.devices or name in with_a_group:
            files[machine.address]["keys/keys.json"] = _json(hashes)
    for address, settings in machine_settings(company, deployments).items():
        files[address]["machine.json"] = _json(settings)
        for name, file in settings.get("compose_files", {}).items():
            if not deployments[name].compose_file:
                files[address][file.removeprefix(f"{FOLDER}/")] = copy_compose_file(company, deployments[name])
    for name, group in company.sleep_groups.items():
        folder = files[company.machines[group.machine].address]  # also without members, so that the last one can leave
        folder[f"sleep-groups/{name}/compose.yaml"] = _yaml(_group_compose(company, name))
        folder[f"sleep-groups/{name}/tgs-gpu.json"] = _json(_group_settings(company, name, deployments))
    for instance in company.router.instances if company.router else ():
        for name, d in deployments.items():
            if d.sleep_groups:
                files[instance.address][f"routes/{name}.yaml"] = _yaml(routes.to_sleeping_copies(company, d))
    return files


def machine_settings(company: Company, deployments: dict[str, Deployment]) -> dict[str, dict]:
    """machine.json of each machine: all that tgs-machine may do there."""
    settings: dict[str, dict] = defaultdict(dict)
    own = managed(deployments)
    if not own:
        return settings
    for machine in company.machines.values():
        if not machine.devices:
            continue
        kinds = {*machine.devices.values()}
        # Of both tiers, so that a change of the tier needs no new file here.
        here = [d for d in own.values() if {device_kind(d.gpu_type), device_kind(d.gpu_type, d.slice)} & kinds]
        settings[machine.address] |= {
            "devices": {device: company.port(device) for device in machine.devices},
            # Maybe none: `tgs` still has to see and stop what ran there before.
            "compose_files": {d.name: d.compose_file or f"{FOLDER}/deployments/{d.name}.yaml" for d in here},
        }
    for instance in company.router.instances:
        settings[instance.address] |= {
            "backends": sorted(machine.address for machine in company.machines.values() if machine.devices),
            "routes": {name: routes.to_own_copies(company, d) for name, d in own.items()},
        }
    return settings


def version(compose_file: str) -> str:
    """As tgs-machine computes it: it changes with every change of the file."""
    return hashlib.sha256(compose_file.encode()).hexdigest()[:12]


# --- GPU machines -----------------------------------------------------------


def copy_compose_file(company: Company, d: ManagedDeployment) -> str:
    """For each copy with devices of its own. tgs-machine sets the TGS_ variables."""
    settings = {"members": [_member(company, d) | {"alone": True}]}
    service = _container(company, "${TGS_DEVICES}", "${TGS_PORT}") | {
        "labels": {f"tgs.{name}": f"${{TGS_{name.upper()}}}" for name in ("deployment", "version", "devices", "port")},
        "configs": [{"source": "settings", "target": str(SETTINGS)}],
    }
    # The settings are in this file, so that a change of the flags changes its version.
    content = json.dumps(settings).replace("$", "$$")
    return _yaml({"services": {"tgs-gpu": service}, "configs": {"settings": {"content": content}}})


def _group_compose(company: Company, name: str) -> dict:
    gpu = str(company.sleep_groups[name].gpu)
    service = _container(company, gpu, str(company.port(gpu)))
    service["volumes"].append(f"{FOLDER}/sleep-groups/{name}:{SETTINGS.parent}:ro")  # so that a changed file arrives
    return {"name": f"tgs-{name}", "services": {"tgs-gpu": service}}


def _container(company: Company, devices: str, port: str) -> dict:
    return {
        "image": company.image,
        "init": True,  # reaps vLLM's engine processes
        "restart": "unless-stopped",
        # tgs-gpu ends earlier: each of its servers has the restart limit of its deployment.
        "stop_grace_period": f"{company.max_restart_limit_s + 10:.0f}s",
        "shm_size": "8gb",  # through it, vLLM's processes exchange data; Docker gives 64 MB
        "runtime": "nvidia",
        "environment": {"NVIDIA_VISIBLE_DEVICES": devices},
        "env_file": [{"path": f"{FOLDER}/.env", "required": False}],  # HF_TOKEN, for private or licensed models
        "ports": [f"{port}:{PORT}"],
        "volumes": [f"{company.model_cache}:/root/.cache/huggingface", f"{FOLDER}/keys:{KEYS.parent}:ro"],
    }


def _group_settings(company: Company, name: str, deployments: dict[str, Deployment]) -> dict:
    members = [
        _member(company, d, _sleep_flags(d, company.gpu_memory_gb(name)))
        | {"memory_mb": round(d.awake_memory_gb * 1000), "main": d.tier == "sleep_group" and d.sleep_groups[0] == name}
        for d in members_of(name, deployments)
    ]
    return {"room_mb": round(room_gb(company, name, deployments) * 1000), "members": members}


def _member(company: Company, d: Deployment, more_flags: Sequence[str] = ()) -> dict:
    """What gpu-proxy/main.go reads as MemberConfig."""
    return {
        "name": d.name,
        "command": [*vllm_command(d), *more_flags],
        "warm_up": {"path": d.warm_up.path, "body": d.warm_up.body | {"model": d.name}},
        "start_s": company.scaler.start_timeout_minutes * 60,
        "wait_s": d.accepted_wait_s,
        "restart_limit_s": d.restart_limit_s,
    }


def vllm_command(d: Deployment) -> list[str]:
    """The server answers to the deployment's name, which its metrics show, and to the names that clients send today:
    those in serving_flags, or else the model's."""
    option = "--served-model-name"
    flags, names = [], [d.model]
    for flag in d.serving_flags:
        flags += flag.split("=", 1) if flag.startswith(f"{option}=") else [flag]
    if option in flags:
        start = flags.index(option)
        end = next((i for i in range(start + 1, len(flags)) if flags[i].startswith("--")), len(flags))
        names = flags[start + 1 : end]
        del flags[start:end]
    return ["vllm", "serve", d.model, option, *dict.fromkeys([d.name, *names]), *flags]


def _sleep_flags(d: Deployment, gpu_memory_gb: float) -> list[str]:
    """In a sleep group, the size of the KV cache is given. Without it, vLLM derives the size from the free memory of
    the whole GPU, which changes when another member wakes or goes to sleep during the load."""
    return [
        "--enable-sleep-mode",
        "--gpu-memory-utilization", f"{d.awake_memory_gb / gpu_memory_gb:.4f}",
        "--kv-cache-memory-bytes", str(round((d.awake_memory_gb - d.weights_gb) * 1e9)),
    ]  # fmt: skip


def _keys(path: Path, deployments: dict[str, Deployment]) -> Keys:
    """The keys in the file stay, also those that a person wrote there. A deployment without one gets one, if its copies
    are those of `tgs`: a team's own compose file checks its own keys."""
    known = load_keys(path) if path.exists() else {}
    own = managed(deployments)
    names = sorted(n for n, d in deployments.items() if d.sleep_groups or n in own and not d.compose_file)
    return {name: known.get(name) or (f"sk-{secrets.token_hex(24)}",) for name in names}


def _json(data: dict) -> str:
    return json.dumps(data, indent=2) + "\n"


def _yaml(data: dict) -> str:
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, width=1000)


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: object) -> bool:
        """A value used twice is written twice: people read these files."""
        return True
