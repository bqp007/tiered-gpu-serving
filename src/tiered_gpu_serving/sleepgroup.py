"""The files of one sleep group. llama-swap runs the members; Traefik sends their requests to it."""

from __future__ import annotations

import itertools
import json
import secrets
import shlex
from pathlib import Path

import yaml

from .settings import Company, Deployment, SleepGroup, pool_gb

FIRST_MEMBER_PORT = 8001  # inside the container; start.py reads the metrics of 64 ports
SLEEP_LIMIT_S = 30  # for a wake, for a sleep, and for the last requests before a sleep
NO_LIMIT = 100_000  # vLLM queues requests itself. Without a value, llama-swap answers the 11th at once with HTTP 429
PID_DIR = "/run/members"  # in RAM: a restarted container must not find old process IDs
CONFIG_DIR = "/etc/llama-swap"
CONTAINER_LOG = "/proc/1/fd/1"  # what `docker logs` shows


def write_group(company: Company, deployments: dict[str, Deployment], group: SleepGroup, out: Path) -> list[Path]:
    """Write machine/ (for the group's GPU machine) and router/ (for each Traefik instance)."""
    members = [deployments[name] for name in group.member_cap_gb]
    folder = out / group.name
    keys = _keys(folder / "machine" / "auth.yaml", group)
    url = f"http://{company.machines[group.machine].address}:{group.port}"
    config = llama_swap_config(company, members, group, _ports(folder / "machine" / "llama-swap.yaml", group))
    public = {"machine/compose.yaml": _yaml(compose_file(group)), "machine/llama-swap.yaml": _yaml(config)}
    secret = {
        "machine/auth.yaml": _yaml(auth_file(keys)),
        "machine/warm-up.json": json.dumps(warm_up_requests(members, keys, config), indent=2),
    }
    for name, key in keys.items():
        added = None if name in group.clients_send_key else key
        secret[f"router/{name}.yaml"] = route_file(name, company.router.domain, url, added)
    for old in (folder / "router").glob("*.yaml"):  # a member that left has its own route now
        old.unlink()
    paths = []
    for name, content in (public | secret).items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600 if name in secret else 0o644)
        path.write_text(content)
        paths.append(path)
    return paths


def llama_swap_config(company: Company, members: list[Deployment], group: SleepGroup, ports: dict[str, int]) -> dict:
    """start.py puts a number in the place of REVISION, a new one each time the settings change."""
    gpu_memory = company.gpu_types[company.machines[group.machine].gpu_type].memory_gb
    models = {}
    for member in members:
        cap, port = group.member_cap_gb[member.name], ports[member.name]
        vllm = f"--revision REVISION --vllm-port {port} --pid-file {PID_DIR}/{member.name}.pid --limit {SLEEP_LIMIT_S}s"
        serve = [
            "vllm", "serve", member.model, "--served-model-name", member.name, *member.serving_flags,
            "--host", "127.0.0.1", "--port", str(port), "--enable-sleep-mode",
            "--gpu-memory-utilization", f"{cap / gpu_memory:.4f}",
        ]  # fmt: skip
        models[member.name] = {
            "cmd": f"member serve {vllm} --port ${{PORT}} --log {CONTAINER_LOG} -- " + shlex.join(serve),
            "cmdStop": f"member sleep {vllm} --serve-pid ${{PID}}",
            "ttl": company.placement.idle_after_minutes * 60,
            "concurrencyLimit": NO_LIMIT,
            "capacities": {"gpu": round(cap * 1000)},
        }
    return {
        "startPort": "2REVISION00",  # of ${PORT}: a server of earlier settings may still hold its own
        "healthCheckTimeout": 600,  # covers a cold start
        "unloadTimeout": 3 * SLEEP_LIMIT_S,  # requests end, vLLM sleeps; past it, llama-swap kills `serve`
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


def route_file(deployment: str, domain: str, url: str, key: str | None) -> str:
    """Its copy list for Traefik. With `key`, Traefik adds the llama-swap key, so clients need none; without,
    the client sends it. Only /v1/ passes: never llama-swap's /api and /upstream, nor vLLM's sleep calls."""
    router = {"rule": f"Host(`{deployment}.{domain}`) && PathPrefix(`/v1/`)", "service": deployment}
    balancer = {
        "strategy": "p2c",
        "servers": [{"url": url}],
        "healthCheck": {"path": "/health", "interval": "5s", "timeout": "3s"},
    }
    http = {"routers": {deployment: router}, "services": {deployment: {"loadBalancer": balancer}}}
    if key is not None:
        router["middlewares"] = [f"{deployment}-key"]
        headers = {"customRequestHeaders": {"Authorization": f"Bearer {key}"}}
        http["middlewares"] = {f"{deployment}-key": {"headers": headers}}
    return _yaml({"http": http})


def _keys(path: Path, group: SleepGroup) -> dict[str, str]:
    """Keep the keys of an earlier run, so that a new member does not lock out the others."""
    known = {}
    if path.exists():
        known = {entry["name"]: entry["key"] for entry in yaml.safe_load(path.read_text())["keys"]}
    return {name: known.get(name) or f"sk-{secrets.token_hex(24)}" for name in group.member_cap_gb}


def _ports(path: Path, group: SleepGroup) -> dict[str, int]:
    """Keep the ports of an earlier run: a new port would restart a member. A new member gets a port that none had."""
    known = {}
    if path.exists():
        models = yaml.safe_load(path.read_text())["models"]
        known = {name: int(model["cmd"].split("--vllm-port ")[1].split()[0]) for name, model in models.items()}
    free = (port for port in itertools.count(FIRST_MEMBER_PORT) if port not in known.values())
    return {name: known.get(name) or next(free) for name in group.member_cap_gb}


def warm_up_requests(members: list[Deployment], keys: dict[str, str], config: dict) -> list[dict]:
    """start.py sends each request once, and again when its `vllm` command has changed."""
    return [
        {
            "model": m.name,
            "key": keys[m.name],
            "path": m.warm_up.path,
            "body": m.warm_up.body | {"model": m.name},
            "vllm": " ".join(shlex.split(config["models"][m.name]["cmd"].partition(" -- ")[2])),
        }
        for m in members
    ]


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
                "tmpfs": [PID_DIR],
                "environment": {
                    "VLLM_SERVER_DEV_MODE": "1",  # vLLM's sleep calls; members stay on localhost
                    "HF_TOKEN": "${HF_TOKEN:-}",  # for models that need a licence or are private
                },
                "ports": [f"{group.port}:8080", f"{group.metrics_port}:9100"],
                "volumes": [
                    f".:{CONFIG_DIR}:ro",  # the folder: a changed file reaches the running container
                    "${MODEL_CACHE:?set MODEL_CACHE to the Hugging Face cache folder}:/root/.cache/huggingface",
                ],
                "deploy": {"resources": {"reservations": {"devices": [gpu]}}},
            },
        },
    }


def _yaml(data: dict) -> str:
    return yaml.safe_dump(data, sort_keys=False, width=1000)
