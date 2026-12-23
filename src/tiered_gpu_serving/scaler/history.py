"""Demand of the scaler's deployments, from Prometheus."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta

from .. import rules
from ..prometheus import MINUTE, Client
from ..settings import Company, Deployment
from .decide import Load

LATEST_MINUTES = 3  # an older last value counts as missing


def traffic(company: Company, start: datetime, end: datetime) -> dict[str, rules.Traffic]:
    """Per deployment in the scaler's list, one value per minute."""
    source = company.prometheus
    client = Client(source.url)
    rps = client.per_minute(source.queries.requests_per_second, source.deployment_label, start, end)
    busy = client.per_minute(source.queries.requests_in_progress, source.deployment_label, start, end)
    unknown = [math.nan] * (int((end - start) / MINUTE) + 1)
    return {n: rules.Traffic(rps.get(n, unknown), busy.get(n, unknown)) for n in company.scaler.deployments}


def measured_floors(company: Company, deployments: dict[str, Deployment], now: datetime) -> dict[str, rules.Floor]:
    past = traffic(company, now - timedelta(days=company.placement.history_days), now)
    return {n: rules.measured_floor(deployments[n], past[n], company.scaler.add_at_load) for n in past}


def demands(deployment: Deployment, past: rules.Traffic) -> list[float]:
    if deployment.capacity is None:
        raise ValueError(f"{deployment.name}: demand needs capacity")
    pairs = zip(past.rps, past.in_progress, strict=True)
    return [rules.demand(rps, busy, deployment.capacity) for rps, busy in pairs]


def load(window: Sequence[float]) -> Load:
    """The load at the end of a window of demands. A gap in the window blocks a removal, not an addition."""
    recent = [v for v in window[-LATEST_MINUTES:] if not math.isnan(v)]
    earlier = window[:-LATEST_MINUTES]
    if not recent:
        return Load()
    complete = not any(math.isnan(v) for v in earlier)
    return Load(recent[-1], max([*earlier, *recent]) if complete else None)
