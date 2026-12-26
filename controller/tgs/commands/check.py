"""What do the settings mean? Can this machine reach everything that they name, and does what runs match them?"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import fields, replace
from datetime import UTC, datetime

from ..connections import prometheus
from ..connections.demand import Demand
from ..connections.observer import MachineError, NotSure, Observer, traefik_state
from ..connections.routes import can_answer, sleeping_services
from ..decisions.copies import planned_copies
from ..decisions.decide import plan_for
from ..settings import Company, Deployment, ManagedDeployment, Placement, ScaledDeployment, Scaler, managed, room_gb
from .files import copy_compose_file, machine_settings, version

Found = Iterator[tuple[str, str | None]]  # what was checked, and the problem, if any


def summary(company: Company, deployments: dict[str, Deployment]) -> Iterator[str]:
    """What follows from the settings: a wrong unit is a valid value, but a person sees that this cannot be meant."""
    devices = Counter(kind for machine in company.machines.values() for kind in machine.devices.values())
    yield "For tgs: " + ", ".join(f"{n} x {kind} ({company.memory_gb[kind]:g} GB)" for kind, n in devices.items())
    rules = {"placement": (company.placement, Placement()), "scaler": (company.scaler, Scaler())}
    for section, (chosen, default) in rules.items():
        for name in (f.name for f in fields(default)):
            if getattr(chosen, name) != getattr(default, name):
                yield f"{section}.{name}: {getattr(chosen, name)}, default {getattr(default, name)}"
    rows = [("deployment", "tier", "copies of its own", "sleeps on", "peak, requests/s", "longest wait")]
    for d in deployments.values():
        peak = d.average_rps and d.peak_to_average and f"{d.average_rps * d.peak_to_average:g}"
        started = d.sleep_groups or isinstance(d, ManagedDeployment)
        rows.append(
            (d.name, d.tier or "-", _own_copies(d), ", ".join(d.sleep_groups) or "-", peak or "unknown")
            + (f"{d.accepted_wait_s:g} s" if started else "-",)
        )
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    yield ""
    for row in rows:
        yield "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
    yield ""
    for d in managed(deployments).values():
        copies = planned_copies(d) if isinstance(d, ScaledDeployment) else d.copies
        if copies > company.places(d):
            yield f"note: {d.name} plans {copies} copies, and the devices of tgs hold {company.places(d)}"
    for d in deployments.values():
        if d.tier == "sleep_group" and len(d.sleep_groups) == 1:
            yield f"note: {d.name} has no second copy: after a failure it answers 503 until it has loaded from disk"
    for group in company.sleep_groups:
        needed_gb = sum(d.awake_memory_gb for d in deployments.values() if d.has_main_copy_in(group))
        if needed_gb > (free_gb := room_gb(company, group, deployments)):
            need = f"need {needed_gb:g} GB, and its GPU has room for {free_gb:g}"
            yield f"note: the main copies in {group} {need}: they take turns"


def _own_copies(d: Deployment) -> str:
    if not isinstance(d, ManagedDeployment):
        return "-" if d.tier else "its team starts them"
    count = f"up to {planned_copies(d)}" if isinstance(d, ScaledDeployment) else d.copies
    return f"{count}, each {d.gpus_per_copy} x {d.device_kind}"


def everything(company: Company, deployments: dict[str, Deployment], observer: Observer) -> Found:
    yield from _metrics(company, deployments)
    for address, settings in machine_settings(company, deployments).items():
        try:
            problem = files_on(company, deployments, address, settings, observer.ask)
        except MachineError as error:
            problem = str(error)
        yield f"{address}: tgs-machine", problem
    yield from _routers(company, deployments, observer.get)
    if managed(deployments):
        yield from _records(company, deployments, observer)


def _metrics(company: Company, deployments: dict[str, Deployment]) -> Found:
    source = company.prometheus
    client = prometheus.Client(source)
    machine_and_gpu = (source.machine_label, source.gpu_label)
    servers = [d.metrics_label for d in deployments.values()]
    for name, labels, expected in [
        ("requests_per_second", (source.deployment_label,), servers),
        ("requests_in_progress", (source.deployment_label,), servers),
        ("wait_in_copy_s", (source.deployment_label,), servers),
        ("copies", (source.deployment_label,), servers),
        ("gpu_utilization", machine_and_gpu, company.machines),
        ("gpu_memory_used_gb", machine_and_gpu, company.machines),
    ]:
        try:
            found = {labels[0] for labels in client.now(getattr(source.queries, name), *labels)}
            problem = _missing("has no data for", expected, found)
        except prometheus.PrometheusError as error:
            problem = str(error)
        yield f"Prometheus: {name}", problem


def files_on(
    company: Company, deployments: dict[str, Deployment], address: str, settings: dict, ask: Callable
) -> str | None:
    """Has the machine the files that `tgs files` writes now? `settings`: its machine.json. MachineError: no answer."""
    answer = ask(company.scaler.ssh_user, address, "config")
    old = {key for key, value in json.loads(json.dumps(settings)).items() if answer.get(key) != value}
    versions = answer.get("versions", {})
    for name, path in settings.get("compose_files", {}).items():
        d = deployments[name]
        # A team's own file only has to be there.
        if name not in versions or (not d.compose_file and versions[name] != version(copy_compose_file(company, d))):
            old.add(path)
    return _missing("run `tgs files` and copy its folder there: not up to date:", old, ())


def _routers(company: Company, deployments: dict[str, Deployment], get: Callable) -> Found:
    sleepers = [name for d in deployments.values() for name in sleeping_services(d)]
    for router in company.router.instances if sleepers or managed(deployments) else ():
        state = traefik_state(get, router.api_url)
        yield f"{router.address}: Traefik's API", None if state else f"no answer at {router.api_url}"
        if state and sleepers:
            up = [name for d in deployments.values() for name in can_answer(d, state)]
            yield f"{router.address}: sleep groups", _missing("these copies cannot answer:", sleepers, up)


def _records(company: Company, deployments: dict[str, Deployment], observer: Observer) -> Found:
    now = datetime.now(UTC)
    try:
        fleet = observer.fleet(company, deployments, now)
    except NotSure as error:
        yield "copies", str(error)
        return
    for name, error in fleet.errors.items():
        if name in company.machines:
            yield f"{company.machines[name].address}: list of copies", error
    # `_routers` has reported a router that does not answer. Here, only the others count.
    fleet = replace(fleet, routes=tuple(route for route in fleet.routes if route is not None))
    needs, _ = Demand().needs(company, deployments, now)  # `_metrics` has reported a Prometheus that does not answer
    for name in managed(deployments):
        plan = plan_for(company, deployments, needs, fleet, name)
        problem = plan.waits_for.get(name)
        if plan.actions or plan.no_room[name]:
            problem = f"differ from its record: run `tgs apply {name}`"
        yield f"{name}: copies", problem
    extra = {copy.deployment for copy in fleet.copies} - set(managed(deployments))
    problem = _missing("still run: `tgs remove <name>` stops them, or add `copies` to the record:", extra, ())
    yield "copies without `copies` in a record", problem


def _missing(text: str, wanted: Iterable, found: Iterable) -> str | None:
    missing = sorted(set(wanted) - set(found))
    return f"{text} {', '.join(map(str, missing))}" if missing else None
