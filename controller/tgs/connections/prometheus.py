"""What this project reads from Prometheus."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from http.client import HTTPException
from pathlib import Path

from ..decisions.traffic import Traffic
from ..settings import Company, Prometheus

MINUTE = timedelta(minutes=1)
TIMEOUT_S = 30
MAX_POINTS = 10_000  # Prometheus refuses more than 11,000 points per series in one answer


class PrometheusError(RuntimeError):
    pass


@dataclass(frozen=True)
class Client:
    source: Prometheus

    def now(self, expr: str, *labels: str) -> dict[tuple[str, ...], float]:
        """The latest value of each series, by its values of `labels`."""
        return {_labels(r, labels, expr): float(r["value"][1]) for r in self._get("query", {"query": expr})}

    def per_minute(self, expr: str, label: str, start: datetime, end: datetime) -> dict[str, list[float]]:
        """One value per minute from start to end, per value of `label`; nan where there is no data."""
        minutes = int((end - start) / MINUTE) + 1
        series: dict[str, list[float]] = {}
        for first in range(0, minutes, MAX_POINTS):
            count = min(MAX_POINTS, minutes - first)
            chunk_start = start + first * MINUTE
            params = {
                "query": expr,
                "start": chunk_start.timestamp(),
                "end": (chunk_start + (count - 1) * MINUTE).timestamp(),
                "step": 60,
            }
            for r in self._get("query_range", params):
                [name] = _labels(r, (label,), expr)
                values = series.setdefault(name, [math.nan] * minutes)
                for time, value in r["values"]:
                    values[first + round((time - chunk_start.timestamp()) / 60)] = float(value)
        return series

    def _get(self, call: str, params: dict[str, object]) -> list[dict]:
        url = self.source.url.rstrip("/")
        request = urllib.request.Request(f"{url}/api/v1/{call}?{urllib.parse.urlencode(params)}")
        try:
            if self.source.token_file:  # read each time, so that a new token needs no restart
                request.add_header("Authorization", f"Bearer {Path(self.source.token_file).read_text().strip()}")
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as error:  # the body says what is wrong with the query
            raise PrometheusError(f"{url}: {error}: {error.read().decode(errors='replace')[:500]}") from error
        except (OSError, HTTPException, ValueError) as error:
            raise PrometheusError(f"{url}: {error}") from error
        return answer["data"]["result"]


def _labels(result: dict, labels: tuple[str, ...], expr: str) -> tuple[str, ...]:
    try:
        return tuple(result["metric"][label] for label in labels)
    except KeyError as error:
        raise PrometheusError(f"no label {error} in the result of: {expr}") from error


def traffic(company: Company, names: Iterable[str], start: datetime, end: datetime) -> dict[str, Traffic]:
    """Per deployment, one value per minute; nan throughout for one that Prometheus does not know."""
    source = company.prometheus
    client = Client(source)
    rps = client.per_minute(source.queries.requests_per_second, source.deployment_label, start, end)
    busy = client.per_minute(source.queries.requests_in_progress, source.deployment_label, start, end)
    unknown = [math.nan] * (int((end - start) / MINUTE) + 1)
    return {name: Traffic(rps.get(name, unknown), busy.get(name, unknown)) for name in names}
