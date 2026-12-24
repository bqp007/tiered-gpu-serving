"""The report from hand-made traffic, and once from Prometheus."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from tiered_gpu_serving.report import Gpu, build_report, render, write_report
from tiered_gpu_serving.rules import Traffic
from tiered_gpu_serving.settings import Capacity, Machine, PlannedFloor, Scaler, SleepGroup

NOW = datetime(2027, 2, 1, 12, tzinfo=UTC)
A100 = "A100-80GB"


def traffic(*rps):
    return Traffic(rps, [0.0] * len(rps))


QUIET, BUSY = traffic(*[1.0] * 10, *[0.0] * 90), traffic(*[5.0] * 99, 10.0)


@pytest.fixture
def small(company):
    """Two machines of three A100 GPUs, and no deployment in the scaler's list."""
    machines = {name: Machine(f"{name}.internal", A100, 3) for name in ("gpu-c", "gpu-d")}
    return replace(company, machines=machines, scaler=Scaler())


@pytest.fixture
def record(deployments):
    """20 GB on one GPU of gpu-c; one copy serves 10 RPS."""
    base = replace(deployments["search-rerank"], gpu_memory_gb=20.0, weights_gb=4.0, capacity=Capacity(10, 16))
    return lambda name, **changes: replace(base, name=name, **changes)


def test_each_deployment_gets_a_tier_and_the_memory_it_frees(small, record):
    records = {
        "large": record("large", setup="whole_gpu", weights_gb=30.0, gpu_memory_gb=74.0),
        "busy": record("busy", gpu_memory_gb=30.0),
        "quiet": record("quiet", gpu_memory_gb=74.0),
        "unknown": record("unknown", outage_accepted=None),
        "silent": record("silent"),
    }
    past = {"large": BUSY, "busy": BUSY, "quiet": QUIET, "unknown": QUIET, "silent": traffic(*[math.nan] * 100)}
    report = build_report(small, records, {}, past, [], NOW)
    # Asleep, a model holds 2 GB. The smallest slice for 4 GB of weights has 10 GB; the peak needs two copies.
    assert [(m.deployment.name, m.suggestion.tier, m.freed_gb) for m in report.moves] == [
        ("quiet", "sleep_group", 72.0),
        ("busy", "slice", 10.0),
        ("large", "whole_gpu", 0.0),
        ("silent", None, None),
        ("unknown", None, None),
    ]
    text = render(report)
    assert "Missing: outage_accepted" in text and "Missing: traffic history" in text
    assert "idle 0%" in text  # why `busy` does not fit a sleep group


def test_the_pool_holds_the_highest_joint_demand_the_fixed_gpus_and_the_headroom(small, record):
    large = {"weights_gb": 30.0, "gpu_memory_gb": 7.0}
    records = {
        "first": record("first", outage_accepted=False, placed_on=("gpu-c", "gpu-d"), **large),
        "second": record("second", **large),
        "third": record("third", outage_accepted=False, placed_on=("gpu-c",), **large),
    }
    past = {"first": traffic(20, 1, 1, 1), "second": traffic(1, 20, 1, 1), "third": traffic(0, 0, 0, 0)}
    used = {(m, gpu): 8.0 for m in ("gpu-c", "gpu-d") for gpu in range(3)} | {("gpu-d", 2): 0.4}
    gpus = [Gpu(machine, number, 0.3, memory) for (machine, number), memory in used.items()]
    report = build_report(small, records, {}, past, gpus, NOW)
    [pool] = [p for p in report.pools if p.gpu_type == A100]
    # 20 RPS need 3 copies. Minute 0: 3 + 1 + 2; minute 1: 2 + 3 + 2. The sum of the peaks would be 8.
    # Five GPUs are in use, four of them by these copies. gpu-c has two floor copies, gpu-d has one.
    assert (pool.peak, pool.fixed, pool.headroom, pool.size, pool.today) == (7, 1, 2, 10, 6)
    assert "| 7 | 1 | 2 | 10 | 6 | 4 |" in render(report)


def test_the_pool_counts_a_planned_floor_and_says_when_the_history_is_short(small, record):
    windows = [PlannedFloor(n, NOW + timedelta(days=day), NOW + timedelta(days=day + 1)) for n, day in ((2, 1), (4, 8))]
    records = {"planned": record("planned", planned_floors=tuple(windows)), "other": record("other")}
    company = replace(small, scaler=Scaler(deployments=("planned", "other")))
    report = build_report(company, records, {}, {"planned": BUSY, "other": BUSY}, [], NOW)
    assert report.pools[0].peak == 4 + 1  # the traffic alone needs 2 + 2
    assert "0.1 of 28 days (provisional)" in render(report)


def test_minutes_in_which_a_sleep_group_is_too_small_are_counted(small, record):
    records = {"one": record("one"), "two": record("two")}
    group = SleepGroup("pair", "gpu-c", 0, 96.0, 8100, 8101, "image", {"one": 40.0, "two": 40.0})  # the pool is 76 GB
    past = {"one": traffic(1, *[0] * 99), "two": traffic(*[0] * 5, 1, *[0] * 94)}
    report = build_report(small, records, {"pair": group}, past, [], NOW)
    # Each one stays active for 10 minutes after its request: both are active in minutes 5 to 9.
    assert "| pair | 5 |" in render(report)


def test_the_report_reads_prometheus_and_writes_one_file(small, record, prometheus_url, tmp_path):
    company = replace(small, prometheus=replace(small.prometheus, url=prometheus_url))
    text = write_report(company, {"chat-small": record("chat-small")}, {}, tmp_path).read_text()
    assert "28.0 of 28 days\n" in text
    assert "| gpu-c | 0 | 25% | 12.0 GB |" in text and "somebody-elses-machine" not in text
    assert "| chat-small | search | 2.00 | 2.00 |" in text
