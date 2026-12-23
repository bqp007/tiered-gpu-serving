"""Expected values come from the design's rules and worked examples, not from the code."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from tiered_gpu_serving.rules import (
    Need,
    Traffic,
    active_minutes,
    ceiling,
    demand,
    floor_at,
    idle_share,
    measured_floor,
    suggest_tier,
    survives_any_failure,
)
from tiered_gpu_serving.settings import Capacity, PlannedFloor

LOAD = 0.7


def traffic(*rps, in_progress=None):
    return Traffic(rps, in_progress or [0.0] * len(rps))


def test_a_minute_stays_active_for_ten_minutes_after_the_last_request():
    active = active_minutes(traffic(1, *[0] * 12), idle_after=10)
    assert active == [True] * 10 + [False] * 3


def test_minutes_without_data_do_not_count_as_idle():
    assert idle_share(traffic(*[math.nan] * 50, *[0] * 50), 10) == 1.0
    assert idle_share(traffic(*[math.nan] * 50), 10) == 0.0


def test_demand_counts_waiting_requests_when_a_copy_is_overloaded():
    # The copy finishes at most 6 requests per second, but 48 are in progress: two copies' worth.
    assert demand(6, 48, Capacity(rps=6, concurrent=24)) == 2


def test_ceiling_follows_the_forecast_and_never_falls_below_the_floor(deployments):
    chat = deployments["chat-large"]  # forecast 40 RPS, one copy serves 6
    assert ceiling(chat, floor=2) == 7
    assert ceiling(chat, floor=9) == 9


@pytest.mark.parametrize(
    "rps, expected",
    [
        ([0.5] * 120, 2),  # no outage accepted
        ([13.0] * 120, 4),  # 13 / 6 at 70% load → 3.1
        ([0.5] * 60 + [8.0] * 60, 5),  # rises 7.5 RPS in one start: 7.5 / 6 in the spare 30% → 4.2
    ],
)
def test_floor_is_the_largest_of_the_counts(deployments, rps, expected):
    assert measured_floor(deployments["chat-large"], traffic(*rps), LOAD).copies == expected


def test_planned_floor_starts_one_copy_start_early_and_ends_with_its_window(deployments):
    start = datetime(2027, 1, 15, 19, tzinfo=UTC)
    window = PlannedFloor(4, start, start + timedelta(hours=2))
    chat = replace(deployments["chat-large"], copy_start_s=180, planned_floors=(window,))
    times = [start - timedelta(minutes=4), start - timedelta(minutes=3), window.end - timedelta(seconds=1), window.end]
    assert [floor_at(2, chat, t) for t in times] == [2, 4, 4, 2]


QUIET = traffic(*[1.0] * 10, *[0.0] * 90)
BUSY = traffic(*[1.0] * 100)


@pytest.mark.parametrize(
    "history, changes, tier",
    [
        (QUIET, {}, 3),
        (BUSY, {}, 2),  # never idle, 1.1 GB fits a slice
        (QUIET, {"needs_isolation": True}, 2),
        (QUIET, {"engine": "other"}, 2),
        (QUIET, {"accepted_wait_s": 0.1}, 2),  # wake estimate 0.3 s
        (QUIET, {"outage_accepted": False}, 2),
        (QUIET, {"capacity": Capacity(1, 16)}, 2),  # its peak fills one copy
        (BUSY, {"weights_gb": 30.0}, 1),  # half of the largest slice is 20 GB
        (BUSY, {"gpus_per_copy": 2}, 1),
        (traffic(), {"new": True}, 3),
        (traffic(), {}, None),
        (QUIET, {"outage_accepted": None}, None),
    ],
)
def test_placement_rule(company, deployments, history, changes, tier):
    record = replace(deployments["search-rerank"], **changes)
    gpu = company.gpu_types[record.gpu_type]
    assert suggest_tier(record, history, gpu, company.placement, LOAD).tier == tier


def test_a_missing_input_that_cannot_change_the_tier_is_not_asked_for(company, deployments):
    record = replace(deployments["search-rerank"], needs_isolation=True, capacity=None)
    suggestion = suggest_tier(record, QUIET, company.gpu_types[record.gpu_type], company.placement, LOAD)
    assert (suggestion.tier, suggestion.missing) == (2, [])


def test_headroom_needs_room_on_one_machine_of_the_right_type():
    types = {"a": "H100", "b": "H100", "c": "A100"}
    two = Need("H100", 2)
    assert survives_any_failure({"a": [two]}, {"a": 0, "b": 2, "c": 0}, types)
    assert not survives_any_failure({"a": [two]}, {"a": 4, "b": 1, "c": 8}, types)
    assert not survives_any_failure({"a": [two, two]}, {"a": 0, "b": 3, "c": 0}, types)
