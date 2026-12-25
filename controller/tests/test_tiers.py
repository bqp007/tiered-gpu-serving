"""Expected values come from the design's rules and worked examples, not from the code."""

import math
from dataclasses import replace

import pytest

from tgs.decisions.tiers import suggest_tier
from tgs.decisions.traffic import Traffic, active_minutes, idle_share

LOAD = 0.7


def traffic(*rps, in_progress=None):
    return Traffic(rps, in_progress or [0.0] * len(rps), [math.nan] * len(rps))


def test_a_minute_stays_active_for_ten_minutes_after_the_last_request():
    active = active_minutes(traffic(1, *[0] * 14, in_progress=[0, 0, 1, *[0] * 12]), idle_after=10)
    assert active == [True] * 12 + [False] * 3


def test_minutes_without_data_do_not_count_as_idle():
    assert idle_share(traffic(*[math.nan] * 50, *[0] * 50), 10) == 1.0
    assert idle_share(traffic(*[math.nan] * 50), 10) == 0.0


@pytest.mark.parametrize("unknown, complete", [(10, True), (11, False), (100, False)])
def test_a_deployment_is_new_until_nine_tenths_of_the_history_are_measured(unknown, complete):
    assert traffic(*[math.nan] * unknown, *[0.0] * (100 - unknown)).complete is complete


QUIET = traffic(*[1.0] * 41, *[0.0] * 59)  # idle in exactly half of the minutes
BUSY = traffic(*[1.0] * 100)


@pytest.mark.parametrize(
    "history, changes, tier",
    [
        (QUIET, {}, "sleep_group"),
        (BUSY, {}, "warm_slice"),  # never idle, 1.1 GB fits a slice
        (QUIET, {"may_share": False}, "warm_slice"),
        (QUIET, {"engine": "other"}, "warm_slice"),
        (QUIET, {"weights_gb": 18.0, "accepted_wait_s": 1.7}, "warm_slice"),  # 18 GB out, 18 GB in, 20 GB/s: 1.8 s
        (QUIET, {"outage_accepted": False}, "warm_slice"),
        (QUIET, {"average_rps": 1}, "warm_slice"),  # its peak fills one copy
        (QUIET, {"average_rps": 1, "copies": "auto"}, "sleep_group"),  # the scaler starts more
        (BUSY, {"weights_gb": 20.0}, "warm_slice"),  # half of the largest slice
        (BUSY, {"weights_gb": 20.1}, "dedicated"),
        (QUIET, {"gpus_per_copy": 2}, "dedicated"),
        (traffic(), {}, None),
        (QUIET, {"outage_accepted": None}, None),
    ],
)
def test_placement_rule(company, deployments, history, changes, tier):
    record = replace(deployments["search-rerank"], **changes)
    gpu = company.gpu_types[record.gpu_type]
    assert suggest_tier(record, history, gpu, company.placement, LOAD).tier == tier


def test_the_share_of_a_slice_for_the_weights_is_a_setting(company, deployments):
    record, rule = replace(deployments["search-rerank"], weights_gb=24.0), company.placement
    gpu = company.gpu_types[record.gpu_type]  # its largest slice has 40 GB
    assert suggest_tier(record, BUSY, gpu, rule, LOAD).tier == "dedicated"
    assert suggest_tier(record, BUSY, gpu, replace(rule, slice_weights_share=0.6), LOAD).tier == "warm_slice"


def test_a_missing_input_that_cannot_change_the_tier_is_not_asked_for(company, deployments):
    record = replace(deployments["search-rerank"], may_share=False, average_rps=None)
    suggestion = suggest_tier(record, QUIET, company.gpu_types[record.gpu_type], company.placement, LOAD)
    assert (suggestion.tier, suggestion.missing) == ("warm_slice", [])
    record = replace(record, weights_gb=None)
    suggestion = suggest_tier(record, BUSY, company.gpu_types[record.gpu_type], company.placement, LOAD)
    assert suggestion.missing == ["weights_gb"]
