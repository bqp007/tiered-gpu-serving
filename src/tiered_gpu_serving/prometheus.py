"""The two calls of Prometheus' HTTP API that this project needs."""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from http.client import HTTPException

MINUTE = timedelta(minutes=1)
_MAX_POINTS = 10_000  # Prometheus refuses more than 11,000 points per series in one answer


class PrometheusError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sample:
    labels: dict[str, str]
    value: float


@dataclass(frozen=True)
class Client:
    url: str
    timeout_s: float = 30

    def query(self, expr: str) -> list[Sample]:
        result = self._get("query", {"query": expr})
        return [Sample(r["metric"], float(r["value"][1])) for r in result]

    def per_minute(self, expr: str, label: str, start: datetime, end: datetime) -> dict[str, list[float]]:
        """One value per minute from start to end, per value of `label`; nan where there is no data."""
        minutes = int((end - start) / MINUTE) + 1
        series: dict[str, list[float]] = {}
        for first in range(0, minutes, _MAX_POINTS):
            count = min(_MAX_POINTS, minutes - first)
            chunk_start = start + first * MINUTE
            params = {
                "query": expr,
                "start": chunk_start.timestamp(),
                "end": (chunk_start + (count - 1) * MINUTE).timestamp(),
                "step": 60,
            }
            for r in self._get("query_range", params):
                name = r["metric"].get(label)
                if name is None:
                    raise PrometheusError(f"no label {label!r} in the result of: {expr}")
                values = series.setdefault(name, [math.nan] * minutes)
                for time, value in r["values"]:
                    values[first + round((time - chunk_start.timestamp()) / 60)] = float(value)
        return series

    def _get(self, call: str, params: dict[str, object]) -> list[dict]:
        url = f"{self.url.rstrip('/')}/api/v1/{call}?{urllib.parse.urlencode(params)}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_s) as response:
                answer = json.load(response)
        except (OSError, HTTPException, ValueError) as error:
            raise PrometheusError(f"{self.url}: {error}") from error
        if answer.get("status") != "success":
            raise PrometheusError(f"{self.url}: {answer.get('error', answer)}")
        return answer["data"]["result"]
