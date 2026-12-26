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
    return Traffic(rps, [0.0] * len(rps), [0.0 if v > 0 else math.nan for v in rps])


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
    base = replace(deployments["docs-search"], average_rps=10, prometheus_name=None, **size)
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


def test_only_a_known_move_from_a_whole_gpu_counts_as_a_free_gpu(small, record):
    whole = {"gpu_memory_gb": None, "may_share": False}
    group = {"tier": "sleep_group", "copies": "auto", "sleep_groups": ("small-1", "small-2")}
    records = {
        "alone": record("alone", **whole),
        "h100": record("h100", gpu_type="H100-80GB", **whole),
        "shares-a-gpu": record("shares-a-gpu", gpu_memory_gb=40.0),
        "too-large": record("too-large", **whole | {"weights_gb": 70.0}),
        "silent": record("silent", **whole),  # a slice would fit, but nobody knows how many
        "silent-shares": record("silent-shares", gpu_type="H100-80GB", gpu_memory_gb=40.0),  # so it frees no whole one
        "in-a-group": record("in-a-group", gpu_memory_gb=None, **group),  # lately with copies of its own
    }
    past = dict.fromkeys(records, QUIET) | dict.fromkeys(["silent", "silent-shares"], traffic(*[math.nan] * 100))
    report = build_report(small, records, past, dict.fromkeys(records, 2.0), [], NOW)
    left = {move.deployment.name: move.freed_gpus for move in report.moves}
    assert math.isnan(left.pop("silent"))
    assert left == {"alone": 2, "h100": 2, "shares-a-gpu": 0, "silent-shares": 0, "too-large": 0, "in-a-group": 0}
    assert "freed by all moves together: A100-80GB at least 2.0, H100-80GB 2.0." in render(report)


def test_the_teams_with_the_most_unused_gpus_come_first(small, record):
    whole = {"gpu_memory_gb": None}
    records = {
        "planned-well": record("planned-well", team="one", **whole),
        # Nobody else can use the rest of a GPU that `tgs` gave to a copy, so the measured 20 GB do not count:
        "planned-badly": record("planned-badly", team="two", may_share=False, tier="dedicated", copies=4),
        "slice": record("slice", team="two", tier="warm_slice", slice="2g.20gb", **whole),
        "not-measured": record("not-measured", team="three", **whole),
        "not-planned": record("not-planned", team="one", average_rps=None, peak_to_average=None, **whole),
    }
    past = {"planned-well": traffic(*[15.0] * 100), "planned-badly": traffic(*[1.0] * 100), "slice": BUSY}
    past |= {"not-measured": traffic(*[math.nan] * 100), "not-planned": BUSY}
    copies = {"planned-well": 2.0, "planned-badly": 4.0, "slice": 1.0, "not-planned": 1.0}
    text = render(build_report(small, records, past, copies, [], NOW))
    # Two copies for 1.5 copies' worth; four for a tenth; a quarter of a GPU, half used. What is not known is not 0.
    teams = ["| two | 4.2 | 4.0 | planned-badly |  |", "| one | 3.0 | at least 0.5 |  |  |"]
    assert "\n".join([*teams, "| three | unknown | unknown |  |  |"]) in text
    assert "| planned-badly | two | 0.1 | 3 | 4.0 | 4.0 | 2% | 10.00 | 1.00 | 30.00 | 1.00 | 0 | no |" in text
    nothing = "unknown | unknown | unknown | 10.00 | unknown | 30.00 | unknown | unknown"
    assert f"| not-measured | three | 0.0 | 3 | {nothing} |" in text


def test_a_copy_that_serves_less_than_its_record_says_shows(small, record):
    waits = [*[0.0] * 90, *[1.7] * 5, *[1.9, math.inf] * 2, math.nan]  # it accepts 6 s, and 30% of that is long
    past = {"short": Traffic([2.0] * 100, [1.0] * 100, waits), "quiet": traffic(*[0.0] * 100)}
    past["waits-not-measured"] = Traffic([2.0] * 100, [1.0] * 100, [math.nan] * 100)
    records = {name: record(name) for name in past}
    minutes = {u.deployment.name: u.full_minutes for u in build_report(small, records, past, {}, [], NOW).uses}
    assert math.isnan(minutes.pop("waits-not-measured"))
    assert minutes == {"short": 4, "quiet": 0}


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
    prometheus.deployments = ("org/chat-4b",)  # what its team called the server
    records = {"chat-small": record("chat-small", prometheus_name="org/chat-4b"), "silent": record("silent")}
    text = write_report(company, records, tmp_path).read_text()
    assert "Days of history: 7. No data: silent\n" in text
    assert "| gpu-c | 0 | 25% | 12.0 GB |" in text and "somebody-elses-machine" not in text
    assert "| chat-small | docs | 7.0 | 3 | 12.0 | 3.0 | 2% | 10.00 | 2.00 | 30.00 | 2.00 | 1" in text
    assert "| silent | docs | 0.0 | 3 | unknown |" in text
