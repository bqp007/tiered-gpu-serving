"""Can this machine reach everything that the settings name, and does what runs match them?"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime

from . import prometheus
from .decide import plan_for
from .files import copy_compose_file, helper_settings, sleeping_balancers, version
from .fleet import MachineError, NotSure, Observer, can_answer, traefik_state
from .settings import Company, Deployment, managed

Found = Iterator[tuple[str, str | None]]  # what was checked, and the problem, if any


def everything(company: Company, deployments: dict[str, Deployment], observer: Observer) -> Found:
    yield from _metrics(company, deployments)
    yield from machines(company, deployments, observer.ask)
    yield from _routers(company, deployments, observer.get)
    if managed(deployments):
        yield from _records(company, deployments, observer)


def _metrics(company: Company, deployments: dict[str, Deployment]) -> Found:
    source = company.prometheus
    client = prometheus.Client(source)
    machine_and_gpu = (source.machine_label, source.gpu_label)
    for name, labels, expected in [
        ("requests_per_second", (source.deployment_label,), deployments),
        ("requests_in_progress", (source.deployment_label,), deployments),
        ("gpu_utilization", machine_and_gpu, company.machines),
        ("gpu_memory_used_gb", machine_and_gpu, company.machines),
    ]:
        try:
            found = {labels[0] for labels in client.now(getattr(source.queries, name), *labels)}
            problem = _missing("has no data for", expected, found)
        except prometheus.PrometheusError as error:
            problem = str(error)
        yield f"Prometheus: {name}", problem


def machines(company: Company, deployments: dict[str, Deployment], ask: Callable) -> Found:
    """tgs-machine answers, and has the files that `tgs files` writes now."""
    versions = {
        name: version(copy_compose_file(company, d)) for name, d in managed(deployments).items() if not d.compose_file
    }
    for address, settings in helper_settings(company, deployments).items():
        try:
            answer = ask(company.scaler.ssh_user, address, "config")
        except MachineError as error:
            yield f"{address}: tgs-machine", str(error)
            continue
        old = {key for key, value in json.loads(json.dumps(settings)).items() if answer.get(key) != value}
        there = answer.get("versions", {})
        # A team's own file only has to be there.
        files = settings.get("compose_files", {}).items()
        old |= {path for name, path in files if name not in there or versions.get(name, there[name]) != there[name]}
        yield f"{address}: tgs-machine", _missing("run `tgs files` and copy its folder there: not up to date:", old, ())


def _routers(company: Company, deployments: dict[str, Deployment], get: Callable) -> Found:
    sleepers = [name for d in deployments.values() for name in sleeping_balancers(d)]
    for router in company.router.instances if sleepers or managed(deployments) else ():
        state = traefik_state(get, router.api_url)
        yield f"{router.address}: Traefik's API", None if state else f"no answer at {router.api_url}"
        if state and sleepers:
            up = [name for d in deployments.values() for name in can_answer(d, state)]
            yield f"{router.address}: sleep groups", _missing("these copies cannot answer:", sleepers, up)


def _records(company: Company, deployments: dict[str, Deployment], observer: Observer) -> Found:
    try:
        fleet = observer.fleet(company, deployments, datetime.now(UTC))
    except NotSure as error:
        yield "copies", str(error)
        return
    for name in managed(deployments):
        plan = plan_for(company, deployments, fleet, name, busy=None)
        yield f"{name}: copies", f"differ from its record: run `tgs apply {name}`" if plan.actions else None
    extra = {copy.deployment for copy in fleet.copies} - set(managed(deployments))
    yield "copies without `copies` in a record", _missing("still run, and nothing here stops them:", extra, ())


def _missing(text: str, wanted: Iterable, found: Iterable) -> str | None:
    missing = sorted(set(wanted) - set(found))
    return f"{text} {', '.join(map(str, missing))}" if missing else None
