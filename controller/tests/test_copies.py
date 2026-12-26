"""Expected values come from the design's rules and worked examples, not from the code."""

import math
from dataclasses import replace

import pytest

from tgs.decisions.copies import Need, Past, measured_floor, need_of, too_busy_to_share
from tgs.decisions.traffic import Traffic
from tgs.settings import Scaler

LOAD = 0.7
GAP = math.nan


def traffic(*rps):
    return Traffic(rps, [0.0] * len(rps), [GAP] * len(rps))


@pytest.mark.parametrize(
    "rps, expected",
    [
        ([0.5] * 120, 2),  # no outage accepted
        ([13.0] * 59 + [GAP] + [13.0] * 90, 4),  # 13 / 6 at 70% load → 3.1; only a whole hour counts
        ([13.0] * 60 + [0.5] * 60, 2),  # the lowest hour counts, not the busiest
    ],
)
def test_the_floor_is_the_largest_of_the_counts(deployments, rps, expected):
    assert measured_floor(deployments["chat-large"], traffic(*rps), LOAD) == expected


@pytest.mark.parametrize(
    "changes, floor, limits",
    [
        ({}, 3, (3, 4)),  # its peak is 4 times the average, which one copy serves
        ({}, 9, (4, 4)),  # nobody pays for more than the plan
        ({}, 1, (2, 4)),  # no outage accepted
        ({"peak_to_average": 3.2}, 1, (2, 4)),
        ({"peak_to_average": 1}, 1, (2, 2)),
        ({"copies": 3}, 5, (3, 3)),
    ],
)
def test_the_record_sets_the_least_and_the_most_copies(company, deployments, changes, floor, limits):
    need = need_of(company, replace(deployments["chat-large"], **changes), Past(floor))
    assert (need.floor, need.ceiling) == limits


@pytest.mark.parametrize("name, planned", [("chat-large", 4), ("chat-small", 2)])
def test_all_planned_copies_of_a_new_deployment_run_whatever_its_traffic(company, deployments, name, planned):
    recent = traffic(*[0.0] * 31)
    need = need_of(company, deployments[name], Past(is_new=True), recent)
    assert need.needed(company.scaler, held=0, serving=0) == planned
    assert need.floor == (2 if name == "chat-large" else 0)  # only the floor keeps other GPUs free


def busy_from(minute, minutes):
    return Traffic([1] * 61, [2 if minute <= m < minute + minutes else 0 for m in range(61)], [GAP] * 61)


BUSY = busy_from(30, 16)  # of the last 31 minutes, more than half
QUIET = busy_from(30, 15)
QUIET_SINCE_A_MINUTE = busy_from(29, 16)
PEAK = replace(BUSY, rps=[*[1] * 60, 5])  # one copy serves 4 RPS
SHORT_PEAK = replace(PEAK, in_progress=QUIET.in_progress)


@pytest.mark.parametrize(
    "copies, recent, held, needed",
    [
        ("auto", BUSY, 0, 1),
        ("auto", QUIET, 1, 0),
        ("auto", QUIET_SINCE_A_MINUTE, 1, 1),  # near the limit, it would start and stop a copy all the time
        ("auto", QUIET_SINCE_A_MINUTE, 0, 0),
        ("auto", PEAK, 0, 2),
        ("auto", PEAK, 2, 2),
        ("auto", SHORT_PEAK, 0, 0),  # its sleeping copies answer
        ("auto", None, 1, 1),  # unknown: it keeps what it has
        ("auto", None, 0, 0),
        (3, BUSY, 0, 0),  # a number is for the other tiers
    ],
)
def test_a_deployment_of_a_sleep_group_has_a_copy_of_its_own_only_while_it_is_too_busy(
    company, deployments, copies, recent, held, needed
):
    need = need_of(company, replace(deployments["chat-small"], copies=copies), recent=recent)
    assert need.needed(company.scaler, held, serving=held) == needed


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
    assert too_busy_to_share(Traffic([0] * 30, minutes, [GAP] * 30), idle_share=0.5) is answer


RULE = Scaler(add_at_load=0.7, load_after_removal=0.6)


@pytest.mark.parametrize(
    "demands, held, needed",
    [
        ([1.21, *[0.2] * 30], 3, 3),  # two copies would have had 60.5%
        ([1.2, *[0.2] * 30], 3, 2),  # one goes at a time
        ([0.61, *[0.2] * 30], 2, 2),
        ([*[0.2] * 10, GAP, *[0.2] * 20], 3, 3),  # a gap blocks a removal
        ([*[0.2] * 10, GAP, *[2.0] * 20], 1, 3),  # but not an addition
        ([*[0.2] * 30, GAP], 3, 3),  # also at the end
        ([*[0.2] * 28, *[2.0], *[GAP] * 2], 1, 3),  # the last value still counts
        ([*[2.0] * 28, *[GAP] * 3], 1, 1),  # now it is too old
        ([*[0.2] * 28, *[GAP] * 3], 3, 3),
    ],
)
def test_the_demand_of_the_recent_minutes_sets_the_number_of_copies(company, deployments, demands, held, needed):
    d = replace(deployments["chat-large"], outage_accepted=True)
    recent = Traffic([v * d.average_rps for v in demands], [GAP] * len(demands), [GAP] * len(demands))
    assert need_of(company, d, Past(1), recent).needed(RULE, held, held) == needed


@pytest.mark.parametrize(
    "waits, held, serving, needed",
    [
        ([*[GAP] * 30, 0.6], 2, 2, 2),  # it accepts 2 s, and 30% of that is a long wait
        ([*[GAP] * 30, 0.61], 2, 2, 3),
        ([*[GAP] * 30, math.inf], 3, 2, 3),  # the third one starts already
        ([math.inf, *[0.0] * 30], 3, 3, 3),  # copies that were full lately are not too many
        ([*[0.0] * 31], 3, 3, 2),
    ],
)
def test_waiting_requests_call_for_a_copy_however_little_traffic_there_is(
    company, deployments, waits, held, serving, needed
):
    recent = Traffic([0.6] * 31, [GAP] * 31, waits)
    assert need_of(company, deployments["chat-large"], Past(1), recent).needed(RULE, held, serving) == needed


def test_the_ceiling_ends_the_growth():
    assert Need(1, 2, demand=9.0, highest=9.0, full=True).needed(RULE, held=2, serving=2) == 2
