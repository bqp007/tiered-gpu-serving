"""What the scaler, `tgs apply` and `tgs check` learn from Prometheus, and when they ask again."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from world import Metrics

from tgs.connections.demand import Demand

NOW = datetime(2027, 1, 4, 12, tzinfo=UTC)
DAY = timedelta(days=1)


class Asked:
    """`chat-large` in the example settings: one copy serves 6 RPS, and 4 copies are planned."""

    def __init__(self, company, deployments):
        self.company, self.records, self.metrics = company, dict(deployments), Metrics()
        self._demand = Demand(self.metrics)

    def need(self, now=NOW):
        needs, self.error = self._demand.needs(self.company, self.records, now)
        return needs["chat-large"]

    def needed(self, now=NOW, held=4):
        return self.need(now).needed(self.company.scaler, held, serving=held)

    def change(self, **changes):
        self.records["chat-large"] = replace(self.records["chat-large"], **changes)


@pytest.fixture
def asked(company, deployments):
    return Asked(company, deployments)


def test_all_planned_copies_are_needed_until_the_history_is_measured(asked):
    asked.metrics.new, asked.metrics.rps["chat-large"] = True, 0.1
    assert asked.needed(held=0) == 4
    asked.metrics.new = False
    assert asked.needed(NOW + timedelta(hours=23)) == 4
    assert asked.needed(NOW + DAY) == 2


def test_all_copies_that_run_are_needed_while_the_history_cannot_be_read(asked):
    asked.metrics.new, asked.metrics.rps["chat-large"] = True, 0.1
    asked.need()
    asked.metrics.past_silent = True
    assert asked.needed(NOW + DAY) == 4 and asked.error == "no answer"
    asked.change(accepted_wait_s=3)  # nothing is measured for this record
    assert asked.needed(NOW + DAY, held=3) == 3


def test_without_a_history_to_wait_for_nothing_is_new(asked):
    asked.metrics.new = True
    asked.company = replace(asked.company, placement=replace(asked.company.placement, history_days=0))
    assert asked.needed(held=0) == 2 and asked.metrics.days_asked == []


def test_floors_are_measured_again_each_day(asked):
    assert asked.need().floor == 2
    asked.metrics.past_rps = 12.0
    assert [asked.need(NOW + later).floor for later in (timedelta(hours=23), DAY)] == [2, 3]


def test_floors_stay_when_they_cannot_be_measured_again_and_change_with_the_record(asked):
    asked.metrics.past_rps = 12.0
    asked.need()
    asked.metrics.silent = True
    assert asked.need(NOW + 2 * DAY).floor == 3
    asked.change(average_rps=5)
    assert asked.need(NOW + 2 * DAY).floor == 2  # the old one no longer counts
    asked.metrics.silent = False
    assert asked.need(NOW + 2 * DAY).floor == 4


def test_floors_are_measured_again_when_their_rule_changes(asked):
    asked.need()
    asked.company = replace(
        asked.company,
        scaler=replace(asked.company.scaler, add_at_load=0.65),
        placement=replace(asked.company.placement, history_days=3),
    )
    asked.need()
    asked.need()
    assert asked.metrics.days_asked == [7, 3]
