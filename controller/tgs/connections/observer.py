"""The only place that reaches machines, copies and routers: over SSH, over HTTP, and through Traefik's API."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.client import HTTPException
from typing import Any

from ..fleet import Action, Fleet, RemoveRoute, SetRoute, Start, free_devices
from ..settings import Company, Deployment, Machine
from . import routes
from .health import Health, Seen

HTTP_TIMEOUT_S = 5
SSH_TIMEOUT_S = 90  # `docker compose up -d` and `down` included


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
        self._health = Health()

    def fleet(self, company: Company, deployments: dict[str, Deployment], now: datetime) -> Fleet:
        """What runs now. The verdict on what is silent needs the looks before."""
        machines = {name: machine for name, machine in company.machines.items() if machine.devices}
        with ThreadPoolExecutor(max_workers=32) as pool:
            traefiks = list(pool.map(lambda i: traefik_state(self.get, i.api_url), company.router.instances))
            results = dict(zip(machines, pool.map(lambda m: self._list(company, m), machines.values()), strict=True))
            errors = {name: str(result) for name, result in results.items() if isinstance(result, MachineError)}
            answers = {name: result for name, result in results.items() if name not in errors}
            if not answers:
                raise NotSure(f"no GPU machine answers: {'; '.join(errors.values())}")
            if not any(traefiks):
                raise NotSure("no Traefik instance answers")
            found = [(name, entry) for name, answer in answers.items() for entry in answer["copies"]]
            urls = [f"http://{machines[name].address}:{entry['port']}" for name, entry in found]
            health = list(pool.map(lambda url: self.get(f"{url}/health"), urls))
            metrics = list(pool.map(lambda url: self.get(f"{url}/metrics"), urls))
        states = [state for state in traefiks if state]
        in_traefik = tuple(routes.read(state) if state else None for state in traefiks)
        listed = {(name, url) for lists in in_traefik if lists for name, route in lists.items() for url in route.urls}
        # A copy that Traefik can reach serves its users, even when this machine cannot reach it.
        reached = {url for state in states for url in routes.healthy_urls(state)}
        seen = [
            Seen(
                deployment=entry["deployment"],
                machine=machine,
                devices=tuple(entry["devices"]),
                url=url,
                runs=entry["state"] == "running",
                started=_time(entry["started_at"]),
                current=entry["current"],
                healthy=answer is not None or url in reached,
                metrics=page or "",
                listed=(entry["deployment"], url) in listed,
            )
            for (machine, entry), url, answer, page in zip(found, urls, health, metrics, strict=True)
        ]
        verdict = self._health.judge(company.scaler, {name: name in answers for name in machines}, seen, now)
        taken = {
            name: {*answer["busy"], *(device for entry in answer["copies"] for device in entry["devices"])}
            for name, answer in answers.items()
        }
        for instance, state in zip(company.router.instances, traefiks, strict=True):
            if not state:
                errors[instance.address] = f"no answer of Traefik's API at {instance.api_url}"
        return Fleet(
            copies=verdict.copies,
            free=free_devices(company, taken),
            unsure=verdict.unsure,
            failed=verdict.failed,
            routes=in_traefik,
            reached=frozenset(reached),
            doubtful=verdict.doubtful,
            sleeping=frozenset(n for n, d in deployments.items() if all(routes.can_answer(d, s) for s in states)),
            errors=errors,
        )

    def act(self, company: Company, action: Action) -> str:
        """The last log lines of a copy that it stopped, else nothing."""
        user = company.scaler.ssh_user
        if isinstance(action, SetRoute | RemoveRoute):
            request = f"unroute {action.deployment}"
            if isinstance(action, SetRoute):
                request = " ".join(["route", action.deployment, *action.urls])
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

    def _list(self, company: Company, machine: Machine) -> dict[str, Any] | MachineError:
        try:
            return self.ask(company.scaler.ssh_user, machine.address, "list")
        except MachineError as error:
            return error


def traefik_state(get: Callable[[str], str | None], api_url: str) -> dict[str, Any] | None:
    """None: no answer, or a page of something else."""
    try:
        return json.loads(get(f"{api_url.rstrip('/')}/api/rawdata") or "null")
    except ValueError:
        return None


def _time(text: str) -> datetime:
    """Docker writes nanoseconds, for example 2027-01-15T12:00:00.123456789Z."""
    return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC)
