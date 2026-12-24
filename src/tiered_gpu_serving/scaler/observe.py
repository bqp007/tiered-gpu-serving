"""What the scaler sees and touches: GPU machines over SSH, copies over HTTP, Traefik's API."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from typing import Any, Literal

from ..settings import Company, Machine
from .decide import Action, Copy, Fleet, Route, SetRoute, Start

HTTP_TIMEOUT_S = 5
SSH_TIMEOUT_S = 90  # `docker compose up -d` and `down` included
AVOID_GPU_FOR = timedelta(hours=1)  # after a copy did not start on it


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
        self._machine_misses: dict[str, int] = {}
        self._copy_misses: dict[str, int] = {}
        self._no_start: dict[tuple[str, int], datetime] = {}  # GPU → when a copy did not start on it

    def fleet(self, company: Company, now: datetime) -> Fleet:
        rule, machines = company.scaler, {name: m for name, m in company.machines.items() if m.scaler_gpus}
        with ThreadPoolExecutor(max_workers=32) as pool:
            traefiks = list(pool.map(self._traefik, [instance.api_url for instance in company.router.instances]))
            answers = dict(zip(machines, pool.map(lambda m: self._list(company, m), machines.values()), strict=True))
            if not any(answers.values()):
                raise NotSure("no GPU machine answers")
            if not any(traefiks):
                raise NotSure("no Traefik instance answers")
            found = [(name, entry) for name, answer in answers.items() if answer for entry in answer["copies"]]
            urls = [f"http://{machines[name].address}:{entry['port']}" for name, entry in found]
            health = list(pool.map(lambda url: self._get(f"{url}/health"), urls))
            metrics = list(pool.map(lambda url: self._get(f"{url}/metrics"), urls))
        routes = tuple(traefik and _copy_lists(traefik) for traefik in traefiks)
        listed = {(name, url) for lists in routes if lists for name, route in lists.items() for url in route.urls}
        # A copy that Traefik can reach serves its users, even when the scaler cannot reach it.
        up = {url for traefik in traefiks if traefik for url in _healthy_urls(traefik)}
        names = [entry["deployment"] for _, entry in found]
        requests = [_requests_in(text, name) for text, name in zip(metrics, names, strict=True)]
        # A new copy is ready only when its metrics name its deployment: another server may answer on its port.
        answered = {
            url: (answer is not None or url in up) and ((name, url) in listed or inside is not None)
            for name, url, answer, inside in zip(names, urls, health, requests, strict=True)
        }
        self._machine_misses = _missed(self._machine_misses, {name: bool(a) for name, a in answers.items()})
        self._copy_misses = _missed(self._copy_misses, answered)

        copies = []
        for name, url, inside, (machine, entry) in zip(names, urls, requests, found, strict=True):
            young = now - _time(entry["started_at"]) < timedelta(minutes=rule.start_timeout_minutes)
            state: Literal["ready", "starting", "failed"]
            if entry["state"] != "running":
                state = "failed"
            elif answered[url]:
                state = "ready"
            elif young and (name, url) not in listed:
                state = "starting"
            else:
                state = "ready" if self._copy_misses[url] < rule.failed_checks else "failed"
            gpus = tuple(entry["gpus"])
            copies.append(Copy(name, machine, gpus, url, state, inside, entry["current"]))
            if state == "failed" and (name, url) not in listed:
                self._no_start |= {(machine, gpu): now for gpu in gpus}
        free = {}
        for name, answer in answers.items():
            if answer:
                taken = {*answer["busy_gpus"], *(gpu for entry in answer["copies"] for gpu in entry["gpus"])}
                free[name] = tuple(gpu for gpu in machines[name].scaler_gpus if gpu not in taken)
        failed = frozenset(name for name, misses in self._machine_misses.items() if misses >= rule.failed_checks)
        self._no_start = {gpu: at for gpu, at in self._no_start.items() if now - at < AVOID_GPU_FOR}
        unsure = frozenset(machines) - frozenset(free) - failed
        return Fleet(tuple(copies), free, unsure, failed, routes, frozenset(up), frozenset(self._no_start))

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
            self._ask(user, address, f"start {action.deployment} {','.join(map(str, action.gpus))}")
        else:
            self._ask(user, address, f"stop {action.deployment} {action.gpu}")

    def _list(self, company: Company, machine: Machine) -> dict[str, Any] | None:
        try:
            return self._ask(company.scaler.ssh_user, machine.address, "list")
        except MachineError:
            return None

    def _traefik(self, api_url: str) -> dict[str, Any] | None:
        answer = self._get(f"{api_url.rstrip('/')}/api/rawdata")
        return None if answer is None else json.loads(answer)


def _missed(before: dict[str, int], answered: dict[str, bool]) -> dict[str, int]:
    """Failed checks in a row. What is gone is forgotten."""
    return {key: 0 if good else before.get(key, 0) + 1 for key, good in answered.items()}


def _copy_lists(traefik: dict[str, Any]) -> dict[str, Route]:
    """The routes that tgs-machine wrote, as Traefik has them."""
    routes = {}
    for key, service in traefik.get("services", {}).items():
        name, _, provider = key.partition("@")
        if provider == "file" and "loadBalancer" in service:
            limit = traefik.get("middlewares", {}).get(f"{name}-limit@file", {}).get("inFlightReq", {}).get("amount")
            routes[name] = Route(frozenset(s["url"] for s in service["loadBalancer"].get("servers", [])), limit)
    return routes


def _healthy_urls(traefik: dict[str, Any]) -> list[str]:
    services = traefik.get("services", {}).values()
    return [url for s in services for url, status in s.get("serverStatus", {}).items() if status == "UP"]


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
