"""How many copies each deployment needs, by its traffic in Prometheus. The scaler, `tgs apply` and `tgs check` ask
here, so that they agree."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta

from ..decisions.copies import Need, Past, measured_floor, need_of, recent_minutes
from ..decisions.traffic import Traffic
from ..settings import Company, Deployment, ManagedDeployment, ScaledDeployment, managed, scaled
from . import prometheus

PAST_EVERY = timedelta(days=1)
ReadTraffic = Callable[[Company, Mapping[str, Deployment], datetime, datetime], dict[str, Traffic]]


class Demand:
    """Measures the history again each day, and when a record or its rule changes."""

    def __init__(self, read_traffic: ReadTraffic = prometheus.traffic):
        self._read_traffic = read_traffic
        self._past: dict[str, Past] = {}
        self._past_at = datetime.min.replace(tzinfo=UTC)
        self._past_for: dict[str, ScaledDeployment] = {}  # the records it was measured for
        self._past_rule: tuple = ()  # the settings it was measured with

    def needs(
        self, company: Company, records: Mapping[str, Deployment], now: datetime
    ) -> tuple[dict[str, Need], str | None]:
        """And what Prometheus answered, when it failed: then all copies that run are needed."""
        error = None
        try:
            self._measure_past(company, scaled(records), now)
        except prometheus.PrometheusError as failure:  # what was measured before stays
            error = str(failure)
        deployments = managed(records)
        recent: dict[str, Traffic] = {}
        try:
            start = now - timedelta(minutes=recent_minutes(company.scaler))
            recent = self._read_traffic(company, deployments, start, now)
        except prometheus.PrometheusError as failure:
            error = str(failure)

        def need(name: str, d: ManagedDeployment) -> Need:
            # The past counts only for the record it was measured for. Without it, a deployment could be new: all its
            # copies are needed, however little traffic there is.
            if self._past_for.get(name) != d:
                return need_of(company, d)
            return need_of(company, d, self._past[name], recent.get(name))

        return {name: need(name, d) for name, d in deployments.items()}, error

    def _measure_past(self, company: Company, deployments: dict[str, ScaledDeployment], now: datetime) -> None:
        days, load = rule = (company.placement.history_days, company.scaler.add_at_load)
        if (deployments, rule) == (self._past_for, self._past_rule) and now - self._past_at < PAST_EVERY:
            return
        past = dict.fromkeys(deployments, Past())
        if days:
            traffic = self._read_traffic(company, deployments, now - timedelta(days), now)
            past = {
                name: Past(measured_floor(d, traffic[name], load), is_new=not traffic[name].complete)
                for name, d in deployments.items()
            }
        self._past, self._past_for, self._past_rule, self._past_at = past, deployments, rule, now
