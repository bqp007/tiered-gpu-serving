"""Past traffic through the scaler's rules, on the machines of the example settings."""

import math
from dataclasses import replace

import pytest

from tgs.commands.replay import render, replay
from tgs.decisions.traffic import Traffic

A100 = "A100-80GB"


@pytest.fixture
def chat(deployments):
    """One copy serves 6 RPS and accepts an outage, and its ceiling is 7 copies."""
    return replace(deployments["chat-large"], name="chat", outage_accepted=True, peak_to_average=7)


def traffic(rps, in_progress=None):
    return Traffic(rps, in_progress or [math.nan] * len(rps), [math.nan] * len(rps))


DAY = [1.3 - 1.2 * math.cos(2 * math.pi * minute / 1440) for minute in range(1440)]  # 0.1 to 2.5 copies' worth


def test_it_shows_what_a_daily_rhythm_would_free(company, chat):
    past = {"chat": replace(traffic([v * 6 for v in DAY]), wait_s=[60.0] * 1440)}  # in the copies of that time
    result = replay(company, {"chat": chat}, past)["chat"]
    assert (result.floor, max(result.needed), result.over_capacity, result.no_room) == (1, 5, 0, 0)
    assert 2 < sum(result.needed) / 1440 < 3.5
    short = replace(chat, peak_to_average=1)
    assert replay(company, {"chat": short}, past)["chat"].over_capacity == sum(v > 1 for v in DAY)


def test_it_compares_with_the_devices_of_today_where_prometheus_knows_them(company, deployments, chat):
    sliced = replace(deployments["chat-small"], name="sliced", tier="warm_slice", slice="1g.10gb", outage_accepted=True)
    records = {
        "chat": chat,
        "sliced": sliced,
        "somewhere": replace(chat, name="somewhere"),
    }
    past = {name: traffic([0.6] * 600) for name in records}
    text = render(company, records, {"chat": 4.0, "sliced": 2.0}, past, replay(company, records, past))
    assert "H100-80GB: needed on average 3.0 GPUs fewer than today" in text
    assert f"{A100} 1g.10gb: needed on average 1.0 slices fewer than today" in text
    assert [line.split()[1] for line in text.splitlines()[2:5]] == ["4.0", "2.0", "unknown"]


def test_it_lends_a_gpu_while_a_sleeping_deployment_is_busy(company, deployments):
    chat = {"chat-small": deployments["chat-small"]}
    past = {"chat-small": traffic([0.5] * 600, [*[0] * 100, *[1] * 200, *[0] * 300])}
    result = replay(company, chat, past)["chat-small"]
    assert (max(result.needed), result.starts, result.over_capacity) == (1, 1, 0)
    assert sum(result.needed) == 230  # from the 16th busy minute to 30 minutes after the 15th quiet one


def test_like_the_scaler_it_keeps_a_lent_gpu_while_the_metrics_are_missing(company, deployments):
    chat = {"chat-small": deployments["chat-small"]}
    busy_then_gap = [*[1] * 100, *[math.nan] * 300, *[0] * 100]
    result = replay(company, chat, {"chat-small": traffic([0.5] * 500, busy_then_gap)})["chat-small"]
    assert result.starts == 1 and sum(result.needed) >= 300 + 80
