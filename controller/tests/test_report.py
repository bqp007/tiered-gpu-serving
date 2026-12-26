"""The report from hand-made traffic, and once from Prometheus."""

import math
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from tgs.commands.report import build_report, render, write_report
from tgs.decisions.traffic import Traffic
from tgs.settings import Machine, SleepGroup

NOW = datetime(2027, 2, 1, 12, tzinfo=UTC)
A100 = "A100-80GB"


def traffic(*rps):
    return Traffic(rps, [0.0] * len(rps), [math.nan] * len(rps))


QUIET, BUSY = traffic(*[1.0] * 10, *[0.0] * 90), traffic(*[5.0] * 99, 10.0)


@pytest.fixture
def small(company):
    """Two machines of three A100 GPUs, and no sleep group."""
    machines = {name: Machine(f"{name}.internal", A100, 3) for name in ("gpu-c", "gpu-d")}
    return replace(company, machines=machines, sleep_groups={})


@pytest.fixture
def record(deployments):
    """One copy holds 20 GB, and serves 10 RPS."""
    size = {"gpu_memory_gb": 20.0, "weights_gb": 4.0, "accepted_wait_s": 6.0}
    base = replace(deployments["docs-search"], average_rps=10, **size)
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
    report = build_report(small, records, past, dict.fromkeys(records, 1), [], NOW)
    # Asleep, a model holds 2 GB, and it has two copies. The smallest slice for 4 GB of weights has 10 GB; the peak
    # needs two.
    assert [(m.deployment.name, m.suggestion.tier, m.freed_gb) for m in report.moves] == [
        ("quiet", "sleep_group", 70.0),
        ("busy", "warm_slice", 10.0),
        ("large", "dedicated", 0.0),
        ("silent", None, pytest.approx(math.nan, nan_ok=True)),
        ("unknown", None, pytest.approx(math.nan, nan_ok=True)),
    ]
    text = render(report)
    assert "Missing: outage_accepted" in text and "Missing: traffic history" in text
    assert "idle 0%" in text  # why `busy` does not fit a sleep group


def test_the_teams_with_the_most_unused_gpus_come_first(small, record):
    whole = {"gpu_memory_gb": None}
    records = {
        "planned-well": record("planned-well", team="one", **whole),
        # Nobody else can use the rest of a GPU that `tgs` gave to a copy, so the measured 20 GB do not count:
        "planned-badly": record("planned-badly", team="two", may_share=False, tier="dedicated", copies=4),
        "slice": record("slice", team="two", tier="warm_slice", slice="2g.20gb", **whole),
        "not-measured": record("not-measured", team="three", **whole),
    }
    past = {"planned-well": traffic(*[15.0] * 100), "planned-badly": traffic(*[1.0] * 100), "slice": BUSY}
    past["not-measured"] = traffic(*[math.nan] * 100)
    copies = {"planned-well": 2.0, "planned-badly": 4.0, "slice": 1.0}
    text = render(build_report(small, records, past, copies, [], NOW))
    # Two copies for 1.5 copies' worth; four for a tenth; a quarter of a GPU, half used.
    assert "| two | 4.2 | 4.0 | planned-badly |  |\n| one | 2.0 | 0.5 |  |  |\n| three | 0.0 | 0.0 |  |  |" in text
    assert "| planned-badly | two | 3 | 4.0 | 4.0 | 2% | 10.00 | 1.00 | 30.00 | 1.00 | 0 | no |" in text
    assert "| not-measured | three | 3 | unknown | unknown | unknown |" in text


def test_a_copy_that_serves_less_than_its_record_says_shows(small, record):
    waits = [*[0.0] * 90, *[1.7] * 5, *[1.9, math.inf] * 2, math.nan]  # it accepts 6 s, and 30% of that is long
    past = {"short": Traffic([2.0] * 100, [1.0] * 100, waits)}
    [use] = build_report(small, {"short": record("short")}, past, {"short": 1.0}, [], NOW).uses
    assert use.full_minutes == 4


def test_minutes_in_which_a_sleep_group_is_too_small_are_counted_also_with_a_machine_lost(small, record):
    # The room is 74 GB in the first group, for one member at a time.
    groups = {"pair": SleepGroup("gpu-c", 0, 96.0), "other": SleepGroup("gpu-d", 0, 96.0)}
    company = replace(small, sleep_groups=groups)
    records = {n: record(n, awake_memory_gb=40.0, sleep_groups=("pair",)) for n in ("one", "two")}
    records["backup"] = record("backup", awake_memory_gb=40.0, sleep_groups=("other", "pair"))
    past = {"one": traffic(1, *[0] * 99), "two": traffic(*[0] * 5, 1, *[0] * 94)}
    past["backup"] = traffic(*[0] * 12, 1, *[0] * 87)
    report = build_report(company, records, past, {}, [], NOW)
    # Each one stays active for 10 minutes after its request: "one" and "two" are both active in minutes 5 to 9.
    # Without gpu-d, "two" also meets "backup", in minutes 12 to 14.
    assert "| pair | 5 | 8 |" in render(report) and "| other | 0 | 0 |" in render(report)


def test_the_report_reads_prometheus_and_writes_one_file(small, record, prometheus, tmp_path):
    company = replace(small, prometheus=replace(small.prometheus, url=prometheus.url))
    text = write_report(company, {"chat-small": record("chat-small")}, tmp_path).read_text()
    assert "7.0 of 7 days\n" in text
    assert "| gpu-c | 0 | 25% | 12.0 GB |" in text and "somebody-elses-machine" not in text
    assert "| chat-small | docs | 3 | 12.0 | 3.0 | 2% | 10.00 | 2.00 | 30.00 | 2.00 | 1" in text
