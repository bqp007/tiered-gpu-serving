"""The scaler's minute with pretend machines, copies, Traefik and Prometheus."""

import shutil
from datetime import UTC, datetime, timedelta

import pytest
from conftest import EXAMPLES
from world import World

from tgs.fleet import Observer
from tgs.prometheus import PrometheusError
from tgs.scaler import Scaler
from tgs.traffic import Traffic

NOW = datetime(2027, 1, 4, 12, tzinfo=UTC)


class Metrics:
    """What Prometheus knows. 6 RPS are one copy's worth of `chat-large`, so its floor is 2."""

    def __init__(self):
        self.silent = False
        self.past_rps = 6.0
        self.busy = {"chat-small": 0}  # minutes with a request in the last 30

    def __call__(self, company, names, start, end):
        if self.silent:
            raise PrometheusError("no answer")
        if end - start > timedelta(days=1):
            return {name: Traffic([self.past_rps] * 60, [0.0] * 60) for name in names}
        minutes = {name: self.busy.get(name, 30) for name in names}
        return {n: Traffic([6.0] * 30, [1.0] * m + [0.0] * (30 - m)) for n, m in minutes.items()}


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


@pytest.fixture
def observe(world, company, deployments):
    observer = Observer(world.ask, world.get)
    return lambda: observer.fleet(company, deployments, NOW)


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
    assert len(world.routes["router-2.internal"]["chat-large"][0]) == 2


def test_the_observer_reads_copies_requests_and_free_devices(observe, world):
    ready = world.add("gpu-a.internal", ("0", "1"))
    new = world.add("gpu-b.internal", age_minutes=2)
    world.add("gpu-b.internal", ("3",), state="stopped")
    world.route_to(ready)
    world.silent.add(new)
    world.add("gpu-c.internal", ("6:1",), "chat-small")
    world.busy = {"gpu-b.internal": ["2"], "gpu-d.internal": ["4"]}
    fleet = observe()
    seen = [(c.devices[0], c.state, c.in_progress) for c in fleet.copies]
    assert seen == [("0", "ready", 3), ("0", "starting", None), ("3", "failed", 3), ("6:1", "ready", 3)]
    assert fleet.free == {
        ("gpu-a", "H100-80GB"): ("2", "3"),
        ("gpu-b", "H100-80GB"): ("1",),
        ("gpu-c", "A100-80GB"): ("4", "5"),
        ("gpu-c", "A100-80GB 1g.10gb"): ("6:0",),
        ("gpu-c", "A100-80GB 2g.20gb"): (),
        ("gpu-c", "A100-80GB 3g.40gb"): ("6:2",),
        ("gpu-d", "A100-80GB"): (),
    }
    assert fleet.doubtful == {("gpu-b", "3")}
    assert fleet.routes[0]["chat-large"].urls == {ready} and fleet.routes[0]["chat-large"].limit == 24
    assert fleet.sleeping == {"search-rerank", "chat-small"}


def test_a_copy_and_a_machine_fail_only_after_three_minutes_without_an_answer(world, company, deployments):
    silent, other = world.add("gpu-a.internal"), world.add("gpu-a.internal", ("1",))
    world.route_to(silent, other)
    world.silent |= {silent, "gpu-b.internal"}
    world.up |= {other}
    observer = Observer(world.ask, world.get)
    seen = [observer.fleet(company, deployments, NOW + timedelta(minutes=m)) for m in (0, 2, 3)]
    assert other in seen[-1].reached and silent not in seen[-1].reached
    assert [fleet.copies[0].state for fleet in seen] == ["ready", "ready", "failed"]
    assert [bool(fleet.unsure) for fleet in seen] == [True, True, False]
    assert seen[-1].failed == {"gpu-b"}


@pytest.mark.parametrize(
    "age_minutes, routed, silent_minutes, state",
    [
        (2, False, 4, "starting"),  # it still starts
        (20, False, 4, "failed"),  # it never got ready
        (2, True, 4, "failed"),  # it was ready before: no patience
        (60, True, 2, "ready"),
    ],
)
def test_how_long_a_silent_copy_is_waited_for(world, company, deployments, age_minutes, routed, silent_minutes, state):
    url = world.add("gpu-a.internal", age_minutes=age_minutes)
    world.route_to(*([url] if routed else []))
    observer = Observer(world.ask, world.get)
    # One good answer in between: the time starts again.
    for minute, silence in [(-9, {url}), (-1, set()), (0, {url}), (silent_minutes, {url})]:
        world.silent = silence
        fleet = observer.fleet(company, deployments, NOW + timedelta(minutes=minute))
    assert fleet.copies[0].state == state


def test_a_new_copy_that_never_serves_its_own_model_fails_and_frees_its_device(world, company, deployments):
    url = world.add("gpu-a.internal", age_minutes=20)
    world.routes["router-1.internal"]["another-model"] = ([url], 24)  # its route still names the reused port
    world.answers_as = "another-model"
    observer = Observer(world.ask, world.get)
    observer.fleet(company, deployments, NOW)
    later = observer.fleet(company, deployments, NOW + timedelta(minutes=3))
    assert later.copies[0].state == "failed" and later.doubtful == {("gpu-a", "0")}


def test_a_copy_that_only_traefik_reaches_is_not_failed(world, company, deployments):
    url = world.add("gpu-a.internal")
    world.route_to(url)
    world.silent, world.up = {url}, {url}
    observer = Observer(world.ask, world.get)
    states = [observer.fleet(company, deployments, NOW + timedelta(minutes=m)).copies[0].state for m in range(5)]
    assert states == ["ready"] * 5


@pytest.mark.parametrize("silent", [{f"gpu-{m}.internal" for m in "abcd"}, {"router-1.internal", "router-2.internal"}])
def test_when_no_machine_or_no_traefik_answers_the_scaler_does_nothing(acting, world, silent):
    world.silent = silent
    assert "no action" in acting.round(NOW) and world.requests == []


def test_a_copy_joins_the_route_only_when_its_own_model_answers(acting, world):
    urls = [world.add("gpu-a.internal"), world.add("gpu-b.internal")]
    world.answers_as = "another-model"
    acting.round(NOW)
    assert world.requests == []
    world.answers_as = None
    acting.round(NOW)
    assert world.routes["router-1.internal"]["chat-large"] == (urls, 48)


def test_a_crashed_copy_is_stopped_and_replaced(acting, world):
    world.route_to(world.add("gpu-a.internal"), world.add("gpu-b.internal", ("2",), state="stopped"))
    acting.round(NOW)
    assert ("gpu-b.internal", "stop chat-large 2") in world.requests
    assert ("gpu-b.internal", "start chat-large 0") in world.requests


def test_floors_are_measured_again_each_week(scaler, metrics):
    assert len(scaler.round(NOW)["actions"]) == 2
    metrics.past_rps = 12.0
    assert scaler.round(NOW + timedelta(days=6)) is None  # nothing new
    assert len(scaler.round(NOW + timedelta(weeks=1))["actions"]) == 3


def test_floors_stay_when_their_weekly_refresh_fails_and_change_with_the_record(scaler, metrics, edit):
    scaler.round(NOW)
    metrics.silent = True
    later = NOW + timedelta(weeks=2)
    assert "actions" in scaler.round(later)
    edit("deployments", "capacity: {rps: 6,", "capacity: {rps: 1,")
    assert len(scaler.round(later)["actions"]) == 2  # the old floor no longer counts, and the least one is 2 as well
    metrics.silent = False
    assert len(scaler.round(later)["actions"]) == 4  # floor 9: as many starts as one minute allows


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
    assert after(16) == ["start chat-small 4"] + ["route chat-small 32 http://gpu-d.internal:9040"] * 2
    assert after(15) == ["route chat-small 32"] * 2 + ["stop chat-small 4"]
