"""The only place that reaches machines, copies and routers: over SSH, over HTTP, and through Traefik's API."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from typing import Any, Literal

from .decide import Action, Copy, Fleet, Route, SetRoute, Start
from .files import sleeping_balancers
from .settings import Company, Deployment, Machine

HTTP_TIMEOUT_S = 5
SSH_TIMEOUT_S = 90  # `docker compose up -d` and `down` included
AVOID_FOR = timedelta(hours=1)  # a device on which a copy did not start


class MachineError(RuntimeError):
    pass


class NotSure(RuntimeError):
    """What we see is more likely the fault of this machine than of the fleet, so nothing is done."""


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
        self.ask, self.get = ask, get
        self._silent_since: dict[str, datetime] = {}  # by machine, and by URL of a copy
        self._no_start: dict[tuple[str, str], datetime] = {}  # device → when a copy did not start on it

    def fleet(self, company: Company, deployments: dict[str, Deployment], now: datetime) -> Fleet:
        rule, machines = company.scaler, {name: m for name, m in company.machines.items() if m.devices}
        with ThreadPoolExecutor(max_workers=32) as pool:
            traefiks = list(pool.map(lambda i: traefik_state(self.get, i.api_url), company.router.instances))
            answers = dict(zip(machines, pool.map(lambda m: self._list(company, m), machines.values()), strict=True))
            if not any(answers.values()):
                raise NotSure("no GPU machine answers")
            if not any(traefiks):
                raise NotSure("no Traefik instance answers")
            found = [(name, entry) for name, answer in answers.items() if answer for entry in answer["copies"]]
            urls = [f"http://{machines[name].address}:{entry['port']}" for name, entry in found]
            health = list(pool.map(lambda url: self.get(f"{url}/health"), urls))
            metrics = list(pool.map(lambda url: self.get(f"{url}/metrics"), urls))
        routes = tuple(traefik and _routes(traefik) for traefik in traefiks)
        listed = {(name, url) for lists in routes if lists for name, route in lists.items() for url in route.urls}
        # A copy that Traefik can reach serves its users, even when this machine cannot reach it.
        up = {url for traefik in traefiks if traefik for url in _healthy_urls(traefik)}
        names = [entry["deployment"] for _, entry in found]
        requests = [_requests_in(text, name) for text, name in zip(metrics, names, strict=True)]
        # A new copy is ready only when its metrics name its deployment: another server may answer on its port.
        answered = {
            url: (answer is not None or url in up) and ((name, url) in listed or inside is not None)
            for name, url, answer, inside in zip(names, urls, health, requests, strict=True)
        }
        good = answered | {name: bool(answer) for name, answer in answers.items()}
        self._silent_since = {key: self._silent_since.get(key, now) for key, answer in good.items() if not answer}

        copies = []
        for name, url, page, inside, (machine, entry) in zip(names, urls, metrics, requests, found, strict=True):
            silent = now - self._silent_since.get(url, now)
            young = now - _time(entry["started_at"]) < timedelta(minutes=rule.start_timeout_minutes)
            state: Literal["ready", "starting", "failed"]
            if entry["state"] != "running":
                state = "failed"
            elif answered[url]:
                state = "ready"
            elif young and (name, url) not in listed:
                state = "starting"
            elif _loads_again(page, name) and silent < timedelta(minutes=rule.start_timeout_minutes):
                state = "starting"
            else:
                state = "ready" if silent < timedelta(minutes=rule.failed_after_minutes) else "failed"
            devices = tuple(entry["devices"])
            copies.append(Copy(name, machine, devices, url, state, inside, entry["current"]))
            if state == "failed" and (name, url) not in listed:
                self._no_start |= {(machine, device): now for device in devices}
        free: dict[tuple[str, str], tuple[str, ...]] = {}
        for name, answer in answers.items():
            if answer:
                taken = {*answer["busy"], *(device for entry in answer["copies"] for device in entry["devices"])}
                for device, kind in machines[name].devices.items():
                    free[name, kind] = (*free.get((name, kind), ()), *([] if device in taken else [device]))
        silent_machines = {name for name in machines if name in self._silent_since}
        long_enough = timedelta(minutes=rule.failed_after_minutes)
        failed = frozenset(name for name in silent_machines if now - self._silent_since[name] >= long_enough)
        self._no_start = {device: at for device, at in self._no_start.items() if now - at < AVOID_FOR}
        return Fleet(
            copies=tuple(copies),
            free=free,
            unsure=frozenset(silent_machines - failed),
            failed=failed,
            routes=routes,
            reached=frozenset(up),
            doubtful=frozenset(self._no_start),
            sleeping=frozenset(
                name for name, d in deployments.items() if all(can_answer(d, t) for t in traefiks if t is not None)
            ),
        )

    def act(self, company: Company, action: Action) -> str:
        """The last log lines of a copy that it stopped, else nothing."""
        user = company.scaler.ssh_user
        if isinstance(action, SetRoute):
            request = f"route {action.deployment} {action.limit} {' '.join(action.urls)}"
            errors = []
            for instance in company.router.instances:
                try:
                    self.ask(user, instance.address, request)
                except MachineError as error:  # the other instance still gets the route; this one next time
                    errors.append(str(error))
            if errors:
                raise MachineError("; ".join(errors))
            return ""
        address = company.machines[action.machine].address
        if isinstance(action, Start):
            self.ask(user, address, f"start {action.deployment} {','.join(action.devices)}")
            return ""
        return self.ask(user, address, f"stop {action.deployment} {action.device}")["log"]

    def _list(self, company: Company, machine: Machine) -> dict[str, Any] | None:
        try:
            return self.ask(company.scaler.ssh_user, machine.address, "list")
        except MachineError:
            return None


def traefik_state(get: Callable[[str], str | None], api_url: str) -> dict[str, Any] | None:
    """None: no answer, or a page of something else."""
    try:
        return json.loads(get(f"{api_url.rstrip('/')}/api/rawdata") or "null")
    except ValueError:
        return None


def _routes(traefik: dict[str, Any]) -> dict[str, Route]:
    """The routes that tgs-machine wrote, as Traefik has them."""
    routes = {}
    for key, service in traefik.get("services", {}).items():
        name = key.removesuffix("-copies@file")
        if name != key:
            limit = traefik.get("middlewares", {}).get(f"{name}-limit@file", {}).get("inFlightReq", {}).get("amount")
            urls = frozenset(s["url"] for s in service["loadBalancer"].get("servers", []))
            routes[name] = Route(urls, limit, sleeping=f"{name}-first@file" in traefik["services"])
    return routes


def can_answer(d: Deployment, traefik: dict[str, Any]) -> list[str]:
    """The Traefik services of its sleeping copies that can."""
    status = {name: service.get("serverStatus", {}) for name, service in traefik.get("services", {}).items()}
    return [name for name in sleeping_balancers(d) if "UP" in status.get(f"{name}@file", {}).values()]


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


def _loads_again(metrics: str | None, deployment: str) -> bool:
    """tgs-gpu starts a server again that ended."""
    states = [f'tgs_gpu_state{{model_name="{deployment}",state="{state}"}}' for state in ("off", "loading")]
    return any(state in (metrics or "") for state in states)


def _time(text: str) -> datetime:
    """Docker writes nanoseconds, for example 2027-01-15T12:00:00.123456789Z."""
    return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
