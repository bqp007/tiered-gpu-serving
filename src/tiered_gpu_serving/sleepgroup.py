"""Part 2: the files of one sleep group. llama-swap runs the members; Traefik sends their requests to it."""

from __future__ import annotations

import json
import secrets
import shlex
from pathlib import Path

import yaml

from .router import route_file
from .settings import Company, Deployment, SettingsError, SleepGroup

PROMETHEUS_IMAGE = "prom/prometheus:v3.17.0"
FIRST_MEMBER_PORT = 8001  # inside the container
SLEEP_LIMIT_S = 30  # past it, the wrapper stops vLLM instead
CONFIG_DIR = "/etc/llama-swap"
CONTAINER_LOG = "/proc/1/fd/1"  # what `docker logs` shows


def write_group(company: Company, deployments: dict[str, Deployment], group: SleepGroup, out: Path) -> list[Path]:
    """Write machine/ (for the group's GPU machine) and router/ (for each Traefik instance)."""
    members = [deployments[name] for name in group.member_cap_gb]
    check_limits(company, members, group)
    folder = out / group.name
    keys = _keys(folder / "machine" / "auth.yaml", group)
    url = f"http://{company.machines[group.machine].address}:{group.port}"
    public = {
        "machine/compose.yaml": _yaml(compose_file(group)),
        "machine/llama-swap.yaml": _yaml(llama_swap_config(company, members, group)),
        "machine/prometheus.yaml": _yaml(metrics_config(company, members)),
    }
    secret = {
        "machine/auth.yaml": _yaml(auth_file(keys)),
        "machine/warm-up.json": json.dumps(warm_up_requests(members, keys), indent=2),
    } | {f"router/{name}.yaml": route_file(name, company.router.domain, url, keys[name]) for name in keys}
    paths = []
    for name, content in (public | secret).items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600 if name in secret else 0o644)
        path.write_text(content)
        paths.append(path)
    return paths


def check_limits(company: Company, members: list[Deployment], group: SleepGroup) -> None:
    """The group limits: every member can be awake alone, and all weights fit the RAM set aside."""
    machine = company.machines[group.machine]
    if not 0 <= group.gpu < machine.gpus:
        raise SettingsError(f"{group.name}: {group.machine} has no GPU {group.gpu}")
    if group.gpu in machine.scaler_gpus:
        raise SettingsError(f"{group.name}: GPU {group.gpu} of {group.machine} is in scaler_gpus; one owner per GPU")
    pool = pool_gb(company, group)
    for member in members:
        where, cap = f"{group.name}: {member.name}", group.member_cap_gb[member.name]
        if member.engine != "vllm":
            raise SettingsError(f"{where}: sleep mode needs vLLM")
        if member.gpus_per_copy != 1:
            raise SettingsError(f"{where}: a sleep group has one GPU, its copies need {member.gpus_per_copy}")
        if member.weights_gb is None or member.warm_up is None:
            raise SettingsError(f"{where}: its record needs weights_gb and warm_up")
        if not member.weights_gb < cap <= pool:
            raise SettingsError(f"{where}: cap {cap:g} GB must exceed its weights and fit the pool of {pool:g} GB")
    weights = sum(member.weights_gb or 0 for member in members)
    if weights > group.ram_gb:
        raise SettingsError(f"{group.name}: the weights need {weights:g} GB of RAM, ram_gb is {group.ram_gb:g}")


def pool_gb(company: Company, group: SleepGroup) -> float:
    """GPU memory for awake members: what all members hold while asleep is not available."""
    memory = company.gpu_types[company.machines[group.machine].gpu_type].memory_gb
    return memory - len(group.member_cap_gb) * company.placement.sleeping_memory_gb


def llama_swap_config(company: Company, members: list[Deployment], group: SleepGroup) -> dict:
    gpu_memory = company.gpu_types[company.machines[group.machine].gpu_type].memory_gb
    models = {}
    for port, member in enumerate(members, FIRST_MEMBER_PORT):
        cap = group.member_cap_gb[member.name]
        vllm = f"--vllm-url http://127.0.0.1:{port} --pid-file /tmp/{member.name}.pid --sleep-timeout {SLEEP_LIMIT_S}s"
        serve = [
            "vllm", "serve", member.model, "--served-model-name", member.name, *member.serving_flags,
            "--host", "127.0.0.1", "--port", str(port), "--enable-sleep-mode",
            "--gpu-memory-utilization", f"{cap / gpu_memory:.4f}",
        ]  # fmt: skip
        start = f"--listen 127.0.0.1:${{PORT}} --wait-timeout 600s --log-file {CONTAINER_LOG}"
        models[member.name] = {
            "cmd": f"vllm-wrapper serve {vllm} {start} -- {shlex.join(serve)}",
            "cmdStop": f"vllm-wrapper sleep {vllm} --stop-pid ${{PID}}",
            "ttl": company.placement.idle_after_minutes * 60,
            "capacities": {"gpu": round(cap * 1000)},
        }
    return {
        "healthCheckTimeout": 600,  # covers a cold start
        "unloadTimeout": 2 * SLEEP_LIMIT_S,  # past it, llama-swap kills the wrapper
        "captureBuffer": 0,  # keep no prompts or responses
        "auth": [{"use": "authFile", "settings": {"path": f"{CONFIG_DIR}/auth.yaml"}}],
        "routing": {
            "router": {
                "use": "capacity",
                "settings": {"capacity": {"pools": {"gpu": round(pool_gb(company, group) * 1000)}}},
            }
        },
        "models": models,
    }


def auth_file(keys: dict[str, str]) -> dict:
    """One key per deployment, for inference on its own model only."""
    return {"keys": [{"name": n, "key": k, "grants": ["inference", {"model": n}]} for n, k in keys.items()]}


def _keys(path: Path, group: SleepGroup) -> dict[str, str]:
    """Keep the keys of an earlier run, so that a new member does not lock out the others."""
    known = {}
    if path.exists():
        known = {entry["name"]: entry["key"] for entry in yaml.safe_load(path.read_text())["keys"]}
    return {name: known.get(name) or f"sk-{secrets.token_hex(24)}" for name in group.member_cap_gb}


def warm_up_requests(members: list[Deployment], keys: dict[str, str]) -> list[dict]:
    return [
        {"model": m.name, "key": keys[m.name], "path": m.warm_up.path, "body": m.warm_up.body | {"model": m.name}}
        for m in members
        if m.warm_up is not None
    ]


def metrics_config(company: Company, members: list[Deployment]) -> dict:
    """A Prometheus agent beside the group: members listen on localhost, so only it can read their metrics."""
    targets = [f"127.0.0.1:{port}" for port, _ in enumerate(members, FIRST_MEMBER_PORT)]
    return {
        "global": {"scrape_interval": "15s"},
        "scrape_configs": [{"job_name": "sleep-group", "static_configs": [{"targets": targets}]}],
        "remote_write": [{"url": f"{company.prometheus.url.rstrip('/')}/api/v1/write"}],
    }


def compose_file(group: SleepGroup) -> dict:
    gpu = {"driver": "nvidia", "device_ids": [str(group.gpu)], "capabilities": ["gpu"]}
    return {
        "name": f"sleep-group-{group.name}",
        "services": {
            "group": {
                "image": group.image,
                "init": True,  # reaps a vLLM process that was stopped
                "restart": "unless-stopped",
                "shm_size": "8gb",
                "environment": {"VLLM_SERVER_DEV_MODE": "1"},  # vLLM's sleep calls; members stay on localhost
                "ports": [f"{group.port}:8080"],
                "volumes": [
                    f"./llama-swap.yaml:{CONFIG_DIR}/llama-swap.yaml:ro",
                    f"./auth.yaml:{CONFIG_DIR}/auth.yaml:ro",
                    f"./warm-up.json:{CONFIG_DIR}/warm-up.json:ro",
                    "${MODEL_CACHE:?set MODEL_CACHE to the Hugging Face cache folder}:/root/.cache/huggingface",
                ],
                "deploy": {"resources": {"reservations": {"devices": [gpu]}}},
            },
            "metrics": {
                "image": PROMETHEUS_IMAGE,
                "restart": "unless-stopped",
                "network_mode": "service:group",
                "command": [
                    "--agent",
                    "--config.file=/etc/prometheus/prometheus.yaml",
                    "--storage.agent.path=/prometheus",
                    "--web.listen-address=127.0.0.1:9090",
                ],
                "volumes": ["./prometheus.yaml:/etc/prometheus/prometheus.yaml:ro"],
            },
        },
    }


def _yaml(data: dict) -> str:
    return yaml.safe_dump(data, sort_keys=False, width=1000)
