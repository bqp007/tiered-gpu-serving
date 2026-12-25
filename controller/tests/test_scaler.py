"""The scaler's minute with pretend machines, copies, Traefik and Prometheus."""

import math
import shutil
from datetime import UTC, datetime, timedelta

import pytest
from conftest import EXAMPLES
from world import World

from tgs.commands.scaler import Scaler
from tgs.connections.observer import Observer
from tgs.connections.prometheus import PrometheusError
from tgs.decisions.traffic import Traffic

NOW = datetime(2027, 1, 4, 12, tzinfo=UTC)


class Metrics:
    """What Prometheus knows. 6 RPS are one copy's worth of `chat-large`, so its floor is 2."""

    def __init__(self):
        self.silent = False
        self.past_rps = 6.0
        self.new = False  # half of the history is missing
        self.rps = {"chat-large": 6.0, "chat-small": 1.0}  # now
        self.busy = {"chat-small": 0}  # of the last 31 minutes, those with a request; None: all are unknown
        self.days_asked = []

    def __call__(self, company, names, start, end):
        if self.silent:
            raise PrometheusError("no answer")
        if end - start > timedelta(days=1):
            self.days_asked.append((end - start).days)
            new = [math.nan] * (60 if self.new else 0)
            return {name: Traffic(new + [self.past_rps] * 60, [0.0] * 60, [0.0] * 60) for name in names}
        minutes = {name: self.busy.get(name, 31) for name in names}
        nothing = [math.nan] * 31
        return {
            name: Traffic(nothing, nothing, nothing)
            if busy is None
            else Traffic([self.rps[name]] * 31, [1.0] * busy + [0.0] * (31 - busy), nothing)
            for name, busy in minutes.items()
        }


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
    return Scaler(tmp_path, Observer(world.ask, world.get), metrics)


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
    assert [a["do"] for a in entry["actions"]] == ["start", "start"]
    assert world.requests == [] and scaler.round(NOW) is None


def test_act_starts_copies_and_pause_stops_every_action(acting, world, edit):
    acting.round(NOW)
    assert world.requests == [
        ("gpu-a.internal", "start chat-large 0"),
        ("gpu-b.internal", "start chat-large 0"),
    ]
    world.requests.clear()
    edit("company", "mode: act", "mode: pause")
    assert acting.round(NOW) == {"mode": "pause"} and world.requests == []


def test_it_waits_while_no_record_asks_for_copies(acting, world, tmp_path):
    (tmp_path / "deployments.yaml").write_text("deployments: []")
    assert acting.round(NOW) == {"no action": "no record has `copies`"} and world.requests == []


def test_a_broken_settings_file_or_missing_metrics_never_stops_a_copy(acting, world, metrics, edit):
    metrics.rps["chat-large"] = 9.0  # enough for three copies
    urls = [world.add("gpu-a.internal"), world.add("gpu-a.internal", ("1",)), world.add("gpu-b.internal")]
    world.route_to(*urls)
    acting.round(NOW)

    metrics.silent = True
    assert acting.round(NOW)["metrics"] == "no answer"
    edit("company", "scaler:", "scaler: [")
    assert "no action" in acting.round(NOW)
    assert world.requests == []


def test_the_route_goes_to_both_traefiks_even_when_one_is_down(acting, world):
    world.add("gpu-a.internal")
    world.add("gpu-b.internal")
    world.silent.add("router-1.internal")
    [action] = acting.round(NOW)["actions"]
    assert action["do"] == "setroute" and "router-1.internal" in action["error"]
    assert len(world.routes["router-2.internal"]["chat-large"]) == 2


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


def test_a_copy_joins_the_route_only_when_its_own_model_answers(acting, world):
    urls = [world.add("gpu-a.internal"), world.add("gpu-b.internal")]
    world.answers_as = "another-model"
    acting.round(NOW)
    assert world.requests == []
    world.answers_as = None
    acting.round(NOW)
    assert world.routes["router-1.internal"]["chat-large"] == urls


def test_a_crashed_copy_is_stopped_and_replaced(acting, world):
    world.route_to(world.add("gpu-a.internal"), world.add("gpu-b.internal", ("2",), state="stopped"))
    acting.round(NOW)
    assert ("gpu-b.internal", "stop chat-large 2") in world.requests
    assert ("gpu-b.internal", "start chat-large 0") in world.requests


def test_a_new_deployment_has_all_planned_copies_until_its_history_is_measured(acting, world, metrics):
    metrics.new, metrics.rps["chat-large"] = True, 0.1

    def copies():
        for _ in range(3):
            acting.round(NOW)
            world.up |= {f"http://{address}:{c['port']}" for address, cs in world.copies.items() for c in cs}
        return sum(copy["deployment"] == "chat-large" for copies in world.copies.values() for copy in copies)

    world.in_progress = 0
    assert copies() == 4
    metrics.new = False
    assert acting.round(NOW + timedelta(hours=23))["actions"] == []
    routes = [a for a in acting.round(NOW + timedelta(days=1))["actions"] if a["do"] == "setroute"]
    # One copy at a time. `chat-small` had its planned copies too, and may share a GPU now.
    assert {a["deployment"]: len(a["urls"]) for a in routes} == {"chat-large": 3, "chat-small": 1}


def test_without_a_history_to_wait_for_nothing_is_new(scaler, metrics, edit):
    metrics.new = True
    edit("company", "scaler:", "placement: {history_days: 0}\nscaler:")
    assert len(scaler.round(NOW)["actions"]) == 2 and metrics.days_asked == []


def test_floors_are_measured_again_each_day(scaler, metrics):
    assert len(scaler.round(NOW)["actions"]) == 2
    metrics.past_rps = 12.0
    assert scaler.round(NOW + timedelta(hours=23)) is None  # nothing new
    assert len(scaler.round(NOW + timedelta(days=1))["actions"]) == 3


def test_floors_stay_when_they_cannot_be_measured_again_and_change_with_the_record(scaler, metrics, edit):
    scaler.round(NOW)
    metrics.silent = True
    later = NOW + timedelta(days=2)
    assert "actions" in scaler.round(later)
    edit("deployments", "average_rps: 6", "average_rps: 2.5")
    assert scaler.round(later) is None  # the old floor no longer counts, and the least one is 2 as well
    metrics.silent = False
    assert len(scaler.round(later)["actions"]) == 4


def test_floors_are_measured_again_when_their_rule_changes(scaler, metrics, edit):
    scaler.round(NOW)
    edit("company", "headroom_scope: no-outage", "headroom_scope: no-outage\n  add_at_load: 0.65")
    edit("company", "scaler:", "placement: {history_days: 3}\nscaler:")
    scaler.round(NOW)
    scaler.round(NOW)
    assert metrics.days_asked == [7, 3]


def test_a_shortage_is_logged_each_minute_and_its_end_once(acting, world):
    world.route_to(world.add("gpu-a.internal"), world.add("gpu-b.internal"))
    assert acting.round(NOW) and acting.round(NOW) is None  # nothing new
    lost = world.copies["gpu-b.internal"].pop()
    world.busy = {"gpu-a.internal": ["1", "2", "3"], "gpu-b.internal": ["0", "1", "2", "3"]}
    acting.round(NOW)
    assert [acting.round(NOW)["no room"] for _ in range(2)] == [{"chat-large": 1}] * 2
    world.copies["gpu-b.internal"].append(lost)
    world.busy = {}
    assert acting.round(NOW)["actions"] == [] and acting.round(NOW) is None


def test_a_fixed_number_of_copies_is_kept_without_metrics(acting, world, metrics, edit):
    edit("deployments", "copies: auto                # follows", "copies: 3  # follows")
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
