"""The scaler's minute with pretend machines, copies, Traefik and Prometheus."""

import json
import shutil
from datetime import UTC, datetime, timedelta

import pytest
from conftest import EXAMPLES

from tiered_gpu_serving.prometheus import PrometheusError
from tiered_gpu_serving.rules import Traffic
from tiered_gpu_serving.scaler.loop import Scaler
from tiered_gpu_serving.scaler.observe import MachineError, Observer

NOW = datetime(2027, 1, 4, 12, tzinfo=UTC)
METRICS = (
    'vllm:num_requests_running{model_name="chat-large"} 2.0\nvllm:num_requests_waiting{model_name="chat-large"} 1.0\n'
)


class World:
    """Answers tgs-machine's requests and HTTP calls for the machines in company.example.yaml."""

    def __init__(self):
        self.copies = {"gpu-a.internal": [], "gpu-b.internal": []}
        self.routes = {"router-1.internal": {}, "router-2.internal": {}}
        self.silent = set()  # addresses or URLs that do not answer
        self.up = set()  # URLs that Traefik reaches
        self.requests = []
        self.busy = []  # GPUs in use by something else
        self.metrics = METRICS
        self.past_rps = 6.0

    def add(self, address, gpus=(0,), state="running", age_minutes=60):
        started = (NOW - timedelta(minutes=age_minutes)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
        port = 9000 + gpus[0]
        entry = {"deployment": "chat-large", "current": True, "gpus": list(gpus), "port": port, "state": state}
        self.copies[address].append(entry | {"started_at": started})
        return f"http://{address}:{port}"

    def list_everywhere(self, *urls):
        for routes in self.routes.values():
            routes["chat-large"] = (list(urls), len(urls) * 24)

    def ask(self, user, address, request):
        if address in self.silent:
            raise MachineError(f"{address}: no answer")
        if request == "list":
            return {"copies": self.copies[address], "busy_gpus": self.busy}
        self.requests.append((address, request))
        if request.startswith("route "):
            _, name, limit, *urls = request.split()
            self.routes[address][name] = (urls, int(limit))
        return {}

    def traffic(self, company, names, start, end):
        """6 RPS now and in the past: one copy's worth, so a floor of 2."""
        if "prometheus" in self.silent:
            raise PrometheusError("no answer")
        rps = self.past_rps if end - start > timedelta(days=1) else 6.0
        return {name: Traffic([rps] * 60, [0.0] * 60) for name in names}

    def get(self, url):
        address = url.split("/")[2].split(":")[0]
        if address in self.silent or url.rsplit("/", 1)[0] in self.silent:
            return None
        if url.endswith("/metrics"):
            return self.metrics
        if url.endswith("/health"):
            return ""
        services, middlewares = {}, {}
        for name, (urls, limit) in self.routes[address].items():
            status = {u: "UP" if u in self.up else "DOWN" for u in urls}
            services[f"{name}@file"] = {"loadBalancer": {"servers": [{"url": u} for u in urls]}, "serverStatus": status}
            middlewares[f"{name}-limit@file"] = {"inFlightReq": {"amount": limit}}
        return json.dumps({"services": services | {"api@internal": {}}, "middlewares": middlewares})


@pytest.fixture
def world():
    return World()


@pytest.fixture
def scaler(world, tmp_path):
    for name in ("company", "deployments"):
        shutil.copy(EXAMPLES / f"{name}.example.yaml", tmp_path / f"{name}.yaml")
    return Scaler(tmp_path, Observer(world.ask, world.get), world.traffic)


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


def test_a_broken_settings_file_or_missing_metrics_never_stops_a_copy(acting, world, edit):
    urls = [world.add("gpu-a.internal"), world.add("gpu-a.internal", (1,)), world.add("gpu-b.internal")]
    world.list_everywhere(*urls)
    acting.round(NOW)

    world.silent.add("prometheus")
    assert acting.round(NOW)["metrics"] == "no answer"
    edit("company", "scaler:", "scaler: [")
    assert "no action" in acting.round(NOW)
    assert world.requests == []


def test_the_list_goes_to_both_traefiks_even_when_one_is_down(acting, world):
    world.add("gpu-a.internal")
    world.add("gpu-b.internal")
    world.silent.add("router-1.internal")
    [action] = acting.round(NOW)["actions"]
    assert action["do"] == "setroute" and "router-1.internal" in action["error"]
    assert len(world.routes["router-2.internal"]["chat-large"][0]) == 2


def test_the_observer_reads_copies_requests_and_free_gpus(company, world):
    ready = world.add("gpu-a.internal", gpus=(0, 1))
    new = world.add("gpu-b.internal", age_minutes=2)
    world.add("gpu-b.internal", (3,), state="stopped")
    world.list_everywhere(ready)
    world.silent.add(new)
    world.busy = [2]
    fleet = Observer(world.ask, world.get).fleet(company, NOW)
    assert [(c.state, c.in_progress) for c in fleet.copies] == [("ready", 3), ("starting", None), ("failed", 3)]
    assert fleet.free_gpus == {"gpu-a": (3,), "gpu-b": (1,)}
    assert fleet.doubtful_gpus == {("gpu-b", 3)}
    assert fleet.routes[0]["chat-large"].urls == {ready} and fleet.routes[0]["chat-large"].limit == 24


def test_a_copy_and_a_machine_fail_only_after_three_missed_checks(company, world):
    silent, other = world.add("gpu-a.internal"), world.add("gpu-a.internal", (1,))
    world.list_everywhere(silent, other)
    world.silent |= {silent, "gpu-b.internal"}
    world.up = {other}
    observer = Observer(world.ask, world.get)
    seen = [observer.fleet(company, NOW) for _ in range(3)]
    assert seen[-1].reached == {other}
    assert [fleet.copies[0].state for fleet in seen] == ["ready", "ready", "failed"]
    assert [bool(fleet.unsure) for fleet in seen] == [True, True, False]
    assert seen[-1].failed == {"gpu-b"}


@pytest.mark.parametrize(
    "age_minutes, listed, silent, state",
    [
        (2, False, 4, "starting"),  # it still starts
        (20, False, 4, "failed"),  # it never got ready
        (2, True, 4, "failed"),  # it was ready before: no patience
        (60, True, 2, "ready"),
    ],
)
def test_how_long_a_silent_copy_is_waited_for(company, world, age_minutes, listed, silent, state):
    url = world.add("gpu-a.internal", age_minutes=age_minutes)
    world.list_everywhere(*([url] if listed else []))
    observer = Observer(world.ask, world.get)
    for silence in ({url}, {url}, set(), *[{url}] * silent):  # one good answer: the count starts again
        world.silent = silence
        fleet = observer.fleet(company, NOW)
    assert fleet.copies[0].state == state


def test_a_new_copy_that_never_serves_its_own_model_fails_and_frees_its_gpu(company, world):
    url = world.add("gpu-a.internal", age_minutes=20)
    world.routes["router-1.internal"]["another-model"] = ([url], 24)  # its list still names the reused port
    world.metrics = METRICS.replace("chat-large", "another-model")
    observer = Observer(world.ask, world.get)
    fleet = [observer.fleet(company, NOW) for _ in range(3)][-1]
    assert fleet.copies[0].state == "failed" and fleet.doubtful_gpus == {("gpu-a", 0)}


def test_a_copy_that_only_traefik_reaches_is_not_failed(company, world):
    url = world.add("gpu-a.internal")
    world.list_everywhere(url)
    world.silent, world.up = {url}, {url}
    observer = Observer(world.ask, world.get)
    assert [observer.fleet(company, NOW).copies[0].state for _ in range(4)] == ["ready"] * 4


@pytest.mark.parametrize("silent", [{"gpu-a.internal", "gpu-b.internal"}, {"router-1.internal", "router-2.internal"}])
def test_when_no_machine_or_no_traefik_answers_the_scaler_does_nothing(acting, world, silent):
    world.silent = silent
    assert "no action" in acting.round(NOW) and world.requests == []


def test_a_copy_joins_the_list_only_when_its_own_model_answers(acting, world):
    urls = [world.add("gpu-a.internal"), world.add("gpu-b.internal")]
    world.metrics = METRICS.replace("chat-large", "another-model")
    acting.round(NOW)
    assert world.requests == []
    world.metrics = METRICS
    acting.round(NOW)
    assert world.routes["router-1.internal"]["chat-large"] == (urls, 48)


def test_a_crashed_copy_is_stopped_and_replaced(acting, world):
    world.list_everywhere(world.add("gpu-a.internal"), world.add("gpu-b.internal", (2,), state="stopped"))
    acting.round(NOW)
    assert ("gpu-b.internal", "stop chat-large 2") in world.requests
    assert ("gpu-b.internal", "start chat-large 0") in world.requests


def test_a_planned_floor_starts_its_copies(scaler):
    evening = datetime(2027, 1, 15, 12, tzinfo=UTC)  # 19:00 in the example's time zone
    assert [action["do"] for action in scaler.round(evening)["actions"]] == ["start"] * 4


def test_floors_are_measured_again_each_week(scaler, world):
    assert len(scaler.round(NOW)["actions"]) == 2
    world.past_rps = 12.0
    assert scaler.round(NOW + timedelta(days=6)) is None  # nothing new
    assert len(scaler.round(NOW + timedelta(weeks=1))["actions"]) == 3


def test_floors_stay_when_their_weekly_refresh_fails_and_change_with_the_record(scaler, world, edit):
    scaler.round(NOW)
    world.silent.add("prometheus")
    later = NOW + timedelta(weeks=2)
    assert "actions" in scaler.round(later)
    edit("deployments", "capacity: {rps: 6,", "capacity: {rps: 1,")
    assert scaler.round(later) is None  # nothing new: the least floor is 2 as well, and the old one no longer counts
    world.silent.clear()
    assert len(scaler.round(later)["actions"]) == 4  # floor 9: as many starts as one minute allows


def test_a_new_record_leaves_the_floors_of_the_others_when_prometheus_is_silent(scaler, world, edit, tmp_path):
    world.list_everywhere(world.add("gpu-a.internal"), world.add("gpu-b.internal"))
    edit("deployments", "capacity: {rps: 6,", "capacity: {rps: 1,")
    scaler.round(NOW)  # floor 9
    world.silent.add("prometheus")
    record = (tmp_path / "deployments.yaml").read_text().split("  - name: chat-large")[1]
    edit("deployments", record, f"{record}\n  - name: another{record}")
    edit("company", "deployments: [chat-large]", "deployments: [chat-large, another]")
    starts = {action["deployment"] for action in scaler.round(NOW)["actions"]}
    assert starts == {"chat-large", "another"}
