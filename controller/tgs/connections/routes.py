"""The route of a deployment: as Traefik's files, and as Traefik shows it in its API.

Only /v1/ passes: vLLM's sleep calls stay unreachable.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..fleet import Route
from ..settings import Company, Deployment, ManagedDeployment

FAILED = ["500", "502-504"]  # another copy may answer. 429 from a sleep group: the request has waited long enough


def wanted(company: Company, d: Deployment, urls: Iterable[str], limit: int) -> Route:
    """The route to these copies, as `read` finds it when Traefik has it."""
    return Route(frozenset(urls), limit, _rule(company, d), _max_body_bytes(company), bool(d.sleep_groups))


# --- The files --------------------------------------------------------------


def to_sleeping_copies(company: Company, d: Deployment, key: str) -> dict:
    """The route to the copies in sleep groups.

    <name>-1, <name>-2   the main copy and the second copy
    <name>-1-if-free     the main copy, unless the request would have to wait for the GPU
    <name>-sleeping      asks <name>-1-if-free, then <name>-2, then <name>-1. Without a second copy: the main copy
    """
    name, services = d.name, {}
    for service, group_name in zip(sleeping_services(d), d.sleep_groups, strict=True):
        group = company.sleep_groups[group_name]
        services[service] = _balancer([company.url(group.machine, str(group.gpu))], f"/health/{name}")
    middlewares = {f"{name}-size": _size(company), f"{name}-key": _header("X-Sleep-Group-Key", key)}
    if len(d.sleep_groups) == 2:
        middlewares[f"{name}-if-free"] = _header("X-Tgs-If-Free", "yes")
        services[f"{name}-1-if-free"] = services[f"{name}-1"] | {"middlewares": [f"{name}-if-free"]}
        services[f"{name}-2-then-1"] = _failover(f"{name}-2", f"{name}-1", FAILED)
        services[f"{name}-sleeping"] = _failover(f"{name}-1-if-free", f"{name}-2-then-1", FAILED)
    router = {"rule": _rule(company, d), "service": f"{name}-sleeping", "middlewares": [f"{name}-size", f"{name}-key"]}
    return {"http": {"routers": {f"{name}-sleeping": router}, "middlewares": middlewares, "services": services}}


def to_own_copies(company: Company, d: ManagedDeployment) -> dict:
    """The route to the copies with devices of their own. tgs-machine fills in their URLs and the limit.

    With a sleeping copy, that one takes what they cannot: requests above the limit too. Without one, a request that
    failed goes to another copy after a second, and one above the limit gets 429.
    """
    name = d.name
    limit = {"inFlightReq": {"amount": 1, "sourceCriterion": {"requestHost": True}}}
    copies = _balancer([], "/health") | {"middlewares": [f"{name}-limit"]}
    copies["loadBalancer"]["strategy"] = "p2c"
    # Before the route to the sleeping copies, which has the same rule.
    router = {"rule": _rule(company, d), "priority": 1000, "service": f"{name}-copies"}
    middlewares, services = {f"{name}-limit": limit}, {f"{name}-copies": copies}
    if d.sleep_groups:
        services[f"{name}-first"] = _failover(f"{name}-copies", f"{name}-sleeping", ["429", *FAILED])
        router |= {"service": f"{name}-first", "middlewares": [f"{name}-size", f"{name}-key"]}
    else:
        middlewares[f"{name}-size"] = _size(company)
        middlewares[f"{name}-again"] = {
            "retry": {
                "attempts": 3,
                "initialInterval": "1s",  # by then, the health check has found the failed copy
                "status": FAILED,
                "retryNonIdempotentMethod": True,
                "maxRequestBodyBytes": -1,  # see _size
            }
        }
        router["middlewares"] = [f"{name}-size", f"{name}-again"]
    return {"http": {"routers": {f"{name}-copies": router}, "middlewares": middlewares, "services": services}}


def sleeping_services(d: Deployment) -> list[str]:
    """The Traefik services of its copies in sleep groups. Their health says whether a copy can answer."""
    names = ["1", "2"] if len(d.sleep_groups) == 2 else ["sleeping"]
    return [f"{d.name}-{name}" for name in names[: len(d.sleep_groups)]]


def _rule(company: Company, d: Deployment) -> str:
    return f"Host(`{d.name}.{company.router.domain}`) && PathPrefix(`/v1/`)"


def _max_body_bytes(company: Company) -> int:
    return company.router.max_body_mb * 1_000_000


def _size(company: Company) -> dict:
    """The only limit for a body: `retry` and `failover` would reserve a limit of theirs in full for each request."""
    limit = _max_body_bytes(company)
    return {"buffering": {"maxRequestBodyBytes": limit, "memRequestBodyBytes": limit, "disableResponseBuffer": True}}


def _header(name: str, value: str) -> dict:
    return {"headers": {"customRequestHeaders": {name: value}}}


def _balancer(urls: list[str], health: str) -> dict:
    check = {"path": health, "interval": "1s", "timeout": "3s"}
    return {"loadBalancer": {"servers": [{"url": url} for url in urls], "healthCheck": check}}


def _failover(service: str, fallback: str, status: list[str]) -> dict:
    errors = {"status": status, "maxRequestBodyBytes": -1}  # see _size
    return {"failover": {"service": service, "fallback": fallback, "errors": errors}}


# --- What Traefik has -------------------------------------------------------
# `traefik` is the answer of its API. There, each name of a file ends with @file.


def read(traefik: dict[str, Any]) -> dict[str, Route]:
    """By deployment: the routes to copies with devices of their own."""
    routers, services, middlewares = (traefik.get(kind, {}) for kind in ("routers", "services", "middlewares"))
    routes = {}
    for key, service in services.items():
        name = key.removesuffix("-copies@file")
        if name == key:
            continue
        routes[name] = Route(
            urls=frozenset(server["url"] for server in service["loadBalancer"].get("servers", [])),
            limit=middlewares.get(f"{name}-limit@file", {}).get("inFlightReq", {}).get("amount"),
            rule=routers.get(f"{name}-copies@file", {}).get("rule"),
            max_body_bytes=middlewares.get(f"{name}-size@file", {}).get("buffering", {}).get("maxRequestBodyBytes"),
            sleeping=f"{name}-first@file" in services,
        )
    return routes


def healthy_urls(traefik: dict[str, Any]) -> set[str]:
    services = traefik.get("services", {}).values()
    return {url for s in services for url, status in s.get("serverStatus", {}).items() if status == "UP"}


def can_answer(d: Deployment, traefik: dict[str, Any]) -> list[str]:
    """The services of its sleeping copies that can."""
    status = {name: service.get("serverStatus", {}) for name, service in traefik.get("services", {}).items()}
    return [name for name in sleeping_services(d) if "UP" in status.get(f"{name}@file", {}).values()]
