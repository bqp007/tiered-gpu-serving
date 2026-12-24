"""Expected values come from the design's rules and worked examples, not from the code."""

import math
from dataclasses import replace

import pytest

from tgs.copies import Bounds, Need, bounds, measured_floor, survives_any_failure, too_busy_to_share
from tgs.traffic import Traffic

LOAD = 0.7


def traffic(*rps):
    return Traffic(rps, [0.0] * len(rps))


@pytest.mark.parametrize(
    "rps, expected",
    [
        ([0.5] * 120, 2),  # no outage accepted
        ([13.0] * 59 + [math.nan] + [13.0] * 90, 4),  # 13 / 6 at 70% load → 3.1; only a whole hour counts
        ([8.0] * 60 + [0.5] * 60, 2),  # a fall is no rise
        ([0.5] * 60 + [3.0, 5.5] + [8.0] * 58, 5),  # rises 7.5 RPS in one start: 7.5 / 6 in the spare 30% → 4.2
    ],
)
def test_floor_is_the_largest_of_the_counts(deployments, rps, expected):
    assert measured_floor(deployments["chat-large"], traffic(*rps), LOAD).copies == expected


@pytest.mark.parametrize(
    "changes, floor, busy, expected",
    [
        ({}, 3, None, (3, 7)),  # forecast 40 RPS, one copy serves 6
        ({}, 9, None, (7, 7)),  # nobody pays for more than the forecast peak
        ({"forecast_peak_rps": 5}, 2, None, (2, 2)),  # no outage accepted
        ({"copies": 3}, 5, None, (3, 3)),
        ({"tier": "sleep_group"}, 3, False, (0, 0)),
        ({"tier": "sleep_group"}, 3, True, (1, 1)),  # lent while it is too busy to share
        ({"tier": "sleep_group"}, 3, None, (0, 1)),  # no metrics: it keeps what it has
        ({"tier": "sleep_group", "copies": 3}, 3, True, (0, 0)),
    ],
)
def test_the_record_sets_the_least_and_the_most_copies(deployments, changes, floor, busy, expected):
    assert bounds(replace(deployments["chat-large"], **changes), floor, busy) == Bounds(*expected)


def test_a_deployment_is_too_busy_to_share_when_it_works_more_than_half_of_the_time(company):
    assert not too_busy_to_share(company, Traffic([1] * 30, [*[2] * 15, *[0] * 14, math.nan]))
    assert too_busy_to_share(company, Traffic([1] * 30, [*[2] * 16, *[0] * 14]))


def test_headroom_needs_room_on_one_machine_with_the_right_devices():
    two = Need("H100", 2)
    free = {("a", "H100"): 0, ("b", "H100"): 2, ("c", "A100"): 0}
    assert survives_any_failure({"a": [two]}, free)
    assert not survives_any_failure({"a": [two]}, free | {("a", "H100"): 4, ("b", "H100"): 1, ("c", "A100"): 8})
    assert not survives_any_failure({"a": [two, two]}, free | {("b", "H100"): 3})
