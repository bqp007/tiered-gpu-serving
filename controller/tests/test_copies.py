"""Expected values come from the design's rules and worked examples, not from the code."""

import math
from dataclasses import replace

import pytest

from tgs.decisions.copies import Need, measured_floor, need_of, too_busy_to_share
from tgs.decisions.traffic import Traffic
from tgs.settings import Scaler

LOAD = 0.7
GAP = math.nan


def traffic(*rps):
    return Traffic(rps, [0.0] * len(rps))


@pytest.mark.parametrize(
    "rps, expected",
    [
        ([0.5] * 120, 2),  # no outage accepted
        ([13.0] * 59 + [GAP] + [13.0] * 90, 4),  # 13 / 6 at 70% load → 3.1; only a whole hour counts
        ([8.0] * 60 + [0.5] * 60, 2),  # a fall is no rise
        ([0.5] * 60 + [3.0, 5.5] + [8.0] * 58, 5),  # rises 7.5 RPS in one start: 7.5 / 6 in the spare 30% → 4.2
    ],
)
def test_the_floor_is_the_largest_of_the_counts(deployments, rps, expected):
    assert measured_floor(deployments["chat-large"], traffic(*rps), LOAD) == expected


@pytest.mark.parametrize(
    "changes, floor, limits",
    [
        ({}, 3, (3, 7)),  # forecast 40 RPS, one copy serves 6
        ({}, 9, (7, 7)),  # nobody pays for more than the forecast peak
        ({}, 1, (2, 7)),  # no outage accepted
        ({"forecast_peak_rps": 5}, 1, (2, 2)),
        ({"copies": 3}, 5, (3, 3)),
    ],
)
def test_the_record_sets_the_least_and_the_most_copies(company, deployments, changes, floor, limits):
    need = need_of(company, replace(deployments["chat-large"], **changes), floor)
    assert (need.floor, need.ceiling) == limits


BUSY = Traffic([1] * 31, [*[2] * 16, *[0] * 15])
QUIET = Traffic([1] * 31, [*[2] * 15, *[0] * 16])


@pytest.mark.parametrize(
    "copies, recent, held, wanted",
    [
        ("auto", BUSY, 0, 1),
        ("auto", QUIET, 1, 0),
        ("auto", None, 1, 1),  # unknown: it keeps what it has
        ("auto", None, 0, 0),
        (3, BUSY, 0, 0),  # a number is for the other tiers
    ],
)
def test_a_deployment_of_a_sleep_group_has_a_copy_of_its_own_only_while_it_is_too_busy(
    company, deployments, copies, recent, held, wanted
):
    need = need_of(company, replace(deployments["chat-small"], copies=copies), 1, recent)
    assert need.wanted(company.scaler, held) == wanted


@pytest.mark.parametrize(
    "busy, quiet, unknown, answer",
    [
        (16, 14, 0, True),  # more than half of the time
        (15, 15, 0, False),
        (16, 0, 14, True),  # busy enough, whatever happened in the gap
        (5, 15, 10, False),
        (6, 14, 10, None),  # the gap decides
    ],
)
def test_a_minute_without_data_is_unknown(busy, quiet, unknown, answer):
    minutes = [*[2] * busy, *[GAP] * unknown, *[0] * quiet]
    assert too_busy_to_share(Traffic([0] * 30, minutes), idle_share=0.5) is answer


RULE = Scaler(add_at_load=0.7, remove_below_load=0.3)


@pytest.mark.parametrize(
    "demands, held, wanted",
    [
        ([0.9, *[0.2] * 30], 3, 3),  # 0.9 is not under 30% of three
        ([0.89, *[0.2] * 30], 3, 2),
        ([*[0.2] * 10, GAP, *[0.2] * 20], 3, 3),  # a gap blocks a removal
        ([*[0.2] * 10, GAP, *[2.0] * 20], 1, 3),  # but not an addition
        ([*[0.2] * 30, GAP], 3, 3),  # also at the end
        ([*[0.2] * 28, *[2.0], *[GAP] * 2], 1, 3),  # the last value still counts
        ([*[2.0] * 28, *[GAP] * 3], 1, 1),  # now it is too old
        ([*[0.2] * 28, *[GAP] * 3], 3, 3),
    ],
)
def test_the_demand_of_the_recent_minutes_sets_the_number_of_copies(company, deployments, demands, held, wanted):
    d = replace(deployments["chat-large"], outage_accepted=True)
    recent = Traffic([v * d.capacity.rps for v in demands], [GAP] * len(demands))
    assert need_of(company, d, 1, recent).wanted(RULE, held) == wanted


def test_the_ceiling_ends_the_growth():
    assert Need(1, 2, demand=9.0, highest=9.0).wanted(RULE, held=1) == 2
