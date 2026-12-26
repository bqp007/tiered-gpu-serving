"""The scaler's rounds with pretend machines, copies, Traefik and Prometheus."""

import shutil
from datetime import UTC, datetime, timedelta

import pytest
from conftest import EXAMPLES
from world import Metrics, World

from tgs.commands.scaler import Scaler
from tgs.connections.demand import Demand
from tgs.connections.observer import Observer

NOW = datetime(2027, 1, 4, 12, tzinfo=UTC)


@pytest.fixture
def metrics():
    return Metrics()


@pytest.fixture
def world(company, deployments):
    return World(company, deployments, NOW)


@pytest.fixture
def scaler(world, metrics, tmp_path):
    for name in ("company", "deployments"):
        shutil.copy(EXAMPLES / f"{name}.example.yaml", tmp_path / f"{name}.yaml")
    return Scaler(tmp_path, Observer(world.ask, world.get), Demand(metrics))


@pytest.fixture
def four(world):
    """The planned copies of `chat-large`."""
    return [world.add(f"gpu-{m}.internal", (gpu,)) for m in "ab" for gpu in "01"]


@pytest.fixture
def edit(scaler, tmp_path):
    """Change a settings file while the scaler runs."""

    def replace_text(name, old, new):
        file = tmp_path / f"{name}.yaml"
        assert old in file.read_text()
        file.write_text(file.read_text().replace(old, new))

    return replace_text


@pytest.fixture
def acting(scaler, edit):
    edit("company", "mode: dry_run", "mode: act")
    return scaler


def test_dry_run_logs_the_actions_once_and_takes_none(scaler, world):
    entry = scaler.round(NOW)
    assert [a["do"] for a in entry["actions"]] == ["start"] * 4
    assert world.requests == [] and scaler.round(NOW) is None


def test_act_starts_copies_and_pause_stops_every_action(acting, world, edit):
    acting.round(NOW)
    assert world.requests == [
        ("gpu-a.internal", "start chat-large 0"),
        ("gpu-b.internal", "start chat-large 0"),
        ("gpu-a.internal", "start chat-large 1"),
        ("gpu-b.internal", "start chat-large 1"),
    ]
    world.requests.clear()
    edit("company", "mode: act", "mode: pause")
    assert acting.round(NOW) == {"mode": "pause"} and world.requests == []


def test_the_traffic_of_this_moment_counts(scaler, metrics):
    now = NOW + timedelta(seconds=50)
    scaler.round(now)
    assert metrics.asked_until == now


def test_the_limit_of_actions_holds_for_a_minute_not_for_a_round(acting, world, metrics, edit):
    edit("company", "headroom_scope: no-outage", "headroom_scope: no-outage\n  actions_per_minute: 3")
    metrics.rps["chat-large"] = 24.0  # enough for four copies

    def starts(seconds):
        acting.round(NOW + timedelta(seconds=seconds))
        return len([request for _, request in world.requests if request.startswith("start")])

    assert [starts(seconds) for seconds in (0, 10, 50, 60)] == [3, 3, 3, 4]


def test_it_waits_while_no_record_asks_for_copies(acting, world, tmp_path):
    (tmp_path / "deployments.yaml").write_text("deployments: []")
    assert acting.round(NOW) == {"no action": "no record has `copies`"} and world.requests == []


def test_a_broken_settings_file_or_missing_metrics_never_stops_a_copy(acting, world, metrics, edit, four):
    world.route_to(*four)
    acting.round(NOW)

    metrics.silent = True
    assert acting.round(NOW)["metrics"] == "no answer"
    edit("company", "scaler:", "scaler: [")
    assert "no action" in acting.round(NOW)
    assert world.requests == []


def test_the_route_goes_to_both_traefiks_even_when_one_is_down(acting, world, four):
    world.silent.add("router-1.internal")
    [action] = acting.round(NOW)["actions"]
    assert action["do"] == "setroute" and "router-1.internal" in action["error"]
    assert len(world.routes["router-2.internal"]["chat-large"]) == 4


@pytest.mark.parametrize("silent", [{f"gpu-{m}.internal" for m in "abcd"}, {"router-1.internal", "router-2.internal"}])
def test_when_no_machine_or_no_traefik_answers_the_scaler_does_nothing(acting, world, silent):
    world.silent = silent
    assert "no action" in acting.round(NOW) and world.requests == []


def test_the_log_says_why_a_machine_or_a_router_does_not_answer(scaler, world):
    world.silent = {"gpu-b.internal", "router-2.internal"}
    assert scaler.round(NOW)["no answer"] == {
        "gpu-b": "gpu-b.internal: no answer",
        "router-2.internal": "no answer of Traefik's API at http://router-2.internal:8080",
    }


def test_a_copy_joins_the_route_only_when_its_own_model_answers(acting, world, four):
    world.answers_as = "another-model"
    acting.round(NOW)
    assert world.requests == []
    world.answers_as = None
    acting.round(NOW)
    assert world.routes["router-1.internal"]["chat-large"] == four


def test_a_crashed_copy_is_stopped_and_replaced(acting, world):
    world.route_to(world.add("gpu-a.internal"), world.add("gpu-b.internal", ("2",), state="stopped"))
    acting.round(NOW)
    assert ("gpu-b.internal", "stop chat-large 2") in world.requests
    assert ("gpu-b.internal", "start chat-large 0") in world.requests


def test_after_its_first_days_a_deployment_that_may_share_gives_its_planned_copies_back(acting, world, metrics):
    metrics.new, world.in_progress = True, 0

    def copies():
        for minute in range(3):  # at most four starts in each
            acting.round(NOW + timedelta(minutes=minute))
            world.up |= {f"http://{address}:{c['port']}" for address, cs in world.copies.items() for c in cs}
        return sorted(copy["deployment"] for copies in world.copies.values() for copy in copies)

    assert copies() == ["chat-large"] * 4 + ["chat-small"] * 2
    metrics.new = False
    assert acting.round(NOW + timedelta(hours=23))["actions"] == []
    [route] = acting.round(NOW + timedelta(days=1))["actions"]  # one copy at a time
    assert (route["do"], route["deployment"], len(route["urls"])) == ("setroute", "chat-small", 1)


def test_a_shortage_is_logged_in_each_round_and_its_end_once(acting, world):
    world.route_to(world.add("gpu-a.internal"), world.add("gpu-b.internal"))
    world.busy = {"gpu-a.internal": ["1", "2", "3"], "gpu-b.internal": ["1", "2", "3"]}
    assert acting.round(NOW) and acting.round(NOW) is None  # nothing new
    lost = world.copies["gpu-b.internal"].pop()
    world.busy["gpu-b.internal"].append("0")
    acting.round(NOW)
    assert [acting.round(NOW)["no room"] for _ in range(2)] == [{"chat-large": 1}] * 2
    world.busy["gpu-b.internal"].remove("0")
    world.copies["gpu-b.internal"].append(lost)
    assert acting.round(NOW)["actions"] == [] and acting.round(NOW) is None


def test_a_fixed_number_of_copies_is_kept_without_metrics(acting, world, metrics, edit):
    edit("deployments", "copies: auto                # all", "copies: 3  # all")
    metrics.silent = True
    acting.round(NOW)
    acting.round(NOW)
    assert len([request for _, request in world.requests if request.startswith("start chat-large")]) == 3


def test_a_sleeping_deployment_gets_a_device_for_as_long_as_it_is_too_busy_to_share(acting, world, metrics):
    world.route_to(world.add("gpu-a.internal"), world.add("gpu-b.internal"))

    def after(busy_minutes):
        world.requests.clear()
        metrics.busy = {"chat-small": busy_minutes}
        for _ in range(4):
            acting.round(NOW)
        return [request.strip() for _, request in world.requests if "chat-small" in request]

    world.in_progress = 0
    assert after(15) == []
    assert after(16) == ["start chat-small 4"] + ["route chat-small http://gpu-d.internal:9040"] * 2
    assert after(None) == []  # without metrics, nobody knows that it is quiet
    assert after(15) == ["route chat-small"] * 2 + ["stop chat-small 4"]
