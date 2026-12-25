"""The report from hand-made traffic, and once from Prometheus."""

import math
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from tgs.commands.report import build_report, render, write_report
from tgs.decisions.traffic import Traffic
from tgs.settings import Capacity, Machine, SleepGroup

NOW = datetime(2027, 2, 1, 12, tzinfo=UTC)
A100 = "A100-80GB"


def traffic(*rps):
    return Traffic(rps, [0.0] * len(rps))


QUIET, BUSY = traffic(*[1.0] * 10, *[0.0] * 90), traffic(*[5.0] * 99, 10.0)


@pytest.fixture
def small(company):
    """Two machines of three A100 GPUs, and no sleep group."""
    machines = {name: Machine(f"{name}.internal", A100, 3) for name in ("gpu-c", "gpu-d")}
    return replace(company, machines=machines, sleep_groups={})


@pytest.fixture
def record(deployments):
    """20 GB on one GPU of gpu-c, and one copy serves 10 RPS."""
    size = {"gpu_memory_gb": 20.0, "weights_gb": 4.0, "accepted_wait_s": 6.0}
    base = replace(deployments["docs-search"], capacity=Capacity(10, 16), **size)
    return lambda name, **changes: replace(base, name=name, **changes)


def test_each_deployment_gets_a_tier_and_the_memory_it_frees(small, record):
    records = {
        "large": record("large", tier="dedicated", weights_gb=30.0, gpu_memory_gb=74.0),
        "busy": record("busy", gpu_memory_gb=30.0),
        "quiet": record("quiet", gpu_memory_gb=74.0),
        "unknown": record("unknown", outage_accepted=None),
        "silent": record("silent"),
    }
    past = {"large": BUSY, "busy": BUSY, "quiet": QUIET, "unknown": QUIET, "silent": traffic(*[math.nan] * 100)}
    report = build_report(small, records, past, [], NOW)
    # Asleep, a model holds 2 GB, and it has two copies. The smallest slice for 4 GB of weights has 10 GB; the peak
    # needs two.
    assert [(m.deployment.name, m.suggestion.tier, m.freed_gb) for m in report.moves] == [
        ("quiet", "sleep_group", 70.0),
        ("busy", "warm_slice", 10.0),
        ("large", "dedicated", 0.0),
        ("silent", None, None),
        ("unknown", None, None),
    ]
    text = render(report)
    assert "Missing: outage_accepted" in text and "Missing: traffic history" in text
    assert "idle 0%" in text  # why `busy` does not fit a sleep group


def test_minutes_in_which_a_sleep_group_is_too_small_are_counted_also_with_a_machine_lost(small, record):
    # The room is 74 GB in the first group, for one member at a time.
    groups = {"pair": SleepGroup("gpu-c", 0, 96.0), "other": SleepGroup("gpu-d", 0, 96.0)}
    company = replace(small, sleep_groups=groups)
    records = {n: record(n, awake_memory_gb=40.0, sleep_groups=("pair",)) for n in ("one", "two")}
    records["backup"] = record("backup", awake_memory_gb=40.0, sleep_groups=("other", "pair"))
    past = {"one": traffic(1, *[0] * 99), "two": traffic(*[0] * 5, 1, *[0] * 94)}
    past["backup"] = traffic(*[0] * 12, 1, *[0] * 87)
    report = build_report(company, records, past, [], NOW)
    # Each one stays active for 10 minutes after its request: "one" and "two" are both active in minutes 5 to 9.
    # Without gpu-d, "two" also meets "backup", in minutes 12 to 14.
    assert "| pair | 5 | 8 |" in render(report) and "| other | 0 | 0 |" in render(report)


def test_the_report_reads_prometheus_and_writes_one_file(small, record, prometheus, tmp_path):
    company = replace(small, prometheus=replace(small.prometheus, url=prometheus.url))
    text = write_report(company, {"chat-small": record("chat-small")}, tmp_path).read_text()
    assert "14.0 of 14 days\n" in text
    assert "| gpu-c | 0 | 25% | 12.0 GB |" in text and "somebody-elses-machine" not in text
    assert "| chat-small | docs | 2.00 | 2.00 |" in text
