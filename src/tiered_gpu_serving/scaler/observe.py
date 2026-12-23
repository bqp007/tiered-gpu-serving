"""What the scaler sees and touches: GPU machines over SSH, copies over HTTP, Traefik's API."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from typing import Any, Literal

from ..settings import Company, Machine
from .decide import Action, Copy, Fleet, Route, SetRoute, Start, Stop

HTTP_TIMEOUT_S = 5
SSH_TIMEOUT_S = 90  # `docker compose up -d` and `down` included


class MachineError(RuntimeError):
    pass


class NotSure(RuntimeError):
    """What the scaler sees is more likely its own fault than the fleet's, so it does nothing this minute."""


def ssh(user: str, address: str, request: str) -> dict[str, Any]:
    """Ask tgs-machine on another machine. `request` holds only names and numbers from checked settings."""
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", f"{user}@{address}", request]
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=SSH_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MachineError(f"{address}: {error}") from error
    if done.returncode != 0:
        raise MachineError(f"{address}: {done.stderr.strip() or f'ssh ended with code {done.returncode}'}")
    try:
        return json.loads(done.stdout)
    except ValueError as error:
        raise MachineError(f"{address}: not an answer of tgs-machine: {done.stdout[:200]!r}") from error


def http_get(url: str) -> str | None:
    """None: no answer, or not a good one."""
    try:
        with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as answer:
            return answer.read().decode()
    except (OSError, HTTPException, ValueError):
        return None


class Observer:
    def __init__(self, ask: Callable[..., dict[str, Any]] = ssh, get: Callable[[str], str | None] = http_get):
        self._ask, self._get = ask, get
        self._misses: Counter[str] = Counter()  # machine or copy URL → failed checks in a row

    def fleet(self, company: Company, now: datetime) -> Fleet:
        machines = {name: m for name, m in company.machines.items() if m.scaler_gpus}
        with ThreadPoolExecutor(max_workers=32) as pool:
            routes = tuple(pool.map(self._routes, [instance.api_url for instance in company.router.instances]))
            answers = dict(zip(machines, pool.map(lambda m: self._list(company, m), machines.values()), strict=True))
            self._count("machine ", {name: answer is not None for name, answer in answers.items()})
            if not any(answers.values()):
                raise NotSure("no GPU machine answers")
            if not any(known is not None for known in routes):
                raise NotSure("no Traefik instance answers")
            found = [(name, entry) for name, answer in answers.items() if answer for entry in answer["copies"]]
            urls = [f"http://{machines[name].address}:{entry['port']}" for name, entry in found]
            health = dict(zip(urls, pool.map(lambda url: self._get(f"{url}/health"), urls), strict=True))
            metrics = dict(zip(urls, pool.map(lambda url: self._get(f"{url}/metrics"), urls), strict=True))
        # A copy that Traefik can reach serves its users, even when the scaler cannot reach it.
        up = {url for known in routes if known for route in known.values() for url in route.up}
        answered = {url: health[url] is not None or url in up for url in urls}
        self._count("copy ", answered)
        listed = {url for known in routes if known for route in known.values() for url in route.urls}

        copies = []
        for url, (machine, entry) in zip(urls, found, strict=True):
            young = now - _time(entry["started_at"]) < timedelta(minutes=company.scaler.start_timeout_minutes)
            state: Literal["ready", "starting", "failed"]
            if entry["state"] != "running":
                state = "failed"
            elif answered[url]:
                state = "ready"
            elif young and url not in listed:
                state = "starting"
            else:
                state = "ready" if self._misses[f"copy {url}"] < company.scaler.failed_checks else "failed"
            in_progress = _requests_in(metrics[url], entry["deployment"])
            where = (entry["deployment"], entry["number"], machine, tuple(entry["gpus"]), entry["port"], url)
            copies.append(Copy(*where, state, in_progress))
        free = {
            name: tuple(
                gpu
                for gpu in machines[name].scaler_gpus
                if gpu not in answer["busy_gpus"] and not any(gpu in entry["gpus"] for entry in answer["copies"])
            )
            for name, answer in answers.items()
            if answer
        }
        silent = [name for name, answer in answers.items() if not answer]
        unsure = frozenset(name for name in silent if self._misses[f"machine {name}"] < company.scaler.failed_checks)
        return Fleet(tuple(copies), free, unsure, routes)

    def act(self, company: Company, action: Action) -> None:
        user = company.scaler.ssh_user
        if isinstance(action, SetRoute):
            request = f"route {action.deployment} {action.limit} {' '.join(action.urls)}"
            errors = []
            for instance in company.router.instances:
                try:
                    self._ask(user, instance.address, request)
                except MachineError as error:  # the other instance still gets the list; this one next minute
                    errors.append(str(error))
            if errors:
                raise MachineError("; ".join(errors))
            return
        address = company.machines[action.machine].address
        if isinstance(action, Start):
            gpus = ",".join(map(str, action.gpus))
            self._ask(user, address, f"start {action.deployment} {action.number} {gpus} {action.port}")
        elif isinstance(action, Stop):
            self._ask(user, address, f"stop {action.deployment} {action.number}")

    def _count(self, kind: str, answered: dict[str, bool]) -> None:
        misses = {f"{kind}{name}": 0 if good else self._misses[f"{kind}{name}"] + 1 for name, good in answered.items()}
        for key in [key for key in self._misses if key.startswith(kind)]:
            del self._misses[key]
        self._misses.update(misses)

    def _list(self, company: Company, machine: Machine) -> dict[str, Any] | None:
        try:
            return self._ask(company.scaler.ssh_user, machine.address, "list")
        except MachineError:
            return None

    def _routes(self, api_url: str) -> dict[str, Route] | None:
        answer = self._get(f"{api_url.rstrip('/')}/api/rawdata")
        if answer is None:
            return None
        data = json.loads(answer)
        routes = {}
        for key, service in (data.get("services") or {}).items():
            name, _, provider = key.partition("@")
            if provider != "file" or "loadBalancer" not in service:
                continue
            limit = (data.get("middlewares") or {}).get(f"{name}-limit@file", {}).get("inFlightReq", {}).get("amount")
            urls = frozenset(server["url"] for server in service["loadBalancer"].get("servers") or [])
            up = frozenset(url for url, status in (service.get("serverStatus") or {}).items() if status == "UP")
            routes[name] = Route(urls, limit, up)
        return routes


def _requests_in(metrics: str | None, deployment: str) -> float | None:
    """Requests that vLLM runs or keeps waiting. None also when another model answers on this port."""
    if metrics is None:
        return None
    names = ("vllm:num_requests_running", "vllm:num_requests_waiting")
    lines = [line for line in metrics.splitlines() if line.split("{")[0] in names]
    values = [float(line.rsplit(" ", 1)[1]) for line in lines if f'model_name="{deployment}"' in line]
    return sum(values) if values else None


def _time(text: str) -> datetime:
    """Docker writes nanoseconds, for example 2027-01-15T12:00:00.123456789Z."""
    return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
