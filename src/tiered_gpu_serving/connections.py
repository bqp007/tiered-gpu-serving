"""Can this machine reach everything that the settings name? Each problem is found before go-live, in one run."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

from . import prometheus
from .scaler.observe import MachineError, http_get, ssh
from .settings import Company, Deployment, scaled


def check(
    company: Company, deployments: dict[str, Deployment], ask: Callable = ssh, get: Callable = http_get
) -> Iterator[tuple[str, str | None]]:
    """What was checked, and the problem found, if any."""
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

    names = scaled(deployments)
    if not names:
        return
    user = company.scaler.ssh_user
    for machine_name, machine in company.machines.items():
        if machine.scaler_gpus:
            here = [name for name, d in names.items() if d.gpu_type == machine.gpu_type]
            needs = {"gpus": machine.scaler_gpus, "compose_files": here}
            yield f"GPU machine {machine_name}: tgs-machine", _machine_problem(ask, user, machine.address, needs)
    backends = [m.address for m in company.machines.values() if m.scaler_gpus]
    for router in company.router.instances:
        needs = {"routes": names, "backends": backends}
        yield f"router {router.address}: tgs-machine", _machine_problem(ask, user, router.address, needs)
        answer = get(f"{router.api_url.rstrip('/')}/api/rawdata")
        yield f"router {router.address}: Traefik's API", None if answer else f"no answer at {router.api_url}"


def _machine_problem(ask: Callable, user: str, address: str, needs: dict[str, Iterable]) -> str | None:
    try:
        config = ask(user, address, "config")
    except MachineError as error:
        return str(error)
    problems = (_missing(f"machine.json: {key} lacks", wanted, config.get(key, ())) for key, wanted in needs.items())
    return "; ".join(filter(None, problems)) or None


def _missing(text: str, wanted: Iterable, found: Iterable) -> str | None:
    missing = sorted(set(wanted) - set(found))
    return f"{text} {', '.join(map(str, missing))}" if missing else None
