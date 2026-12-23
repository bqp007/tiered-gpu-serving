"""The scaler's minute with pretend machines, copies, Traefik and Prometheus."""

import json
import shutil
from datetime import UTC, datetime, timedelta

import pytest
from conftest import EXAMPLES

from tiered_gpu_serving.prometheus import PrometheusError
from tiered_gpu_serving.rules import Floor, Traffic
from tiered_gpu_serving.scaler import history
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

    def add(self, address, number=1, gpus=(0,), port=9000, state="running", age_minutes=60):
        started = (NOW - timedelta(minutes=age_minutes)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
        entry = {"deployment": "chat-large", "number": number, "gpus": list(gpus), "port": port, "state": state}
        self.copies[address].append(entry | {"started_at": started})
        return f"http://{address}:{port}"

    def list_everywhere(self, *urls):
        for routes in self.routes.values():
            routes["chat-large"] = (list(urls), len(urls) * 24)

    def ask(self, user, address, request):
        if address in self.silent:
            raise MachineError(f"{address}: no answer")
        if request == "list":
            return {"copies": self.copies[address], "busy_gpus": []}
        self.requests.append((address, request))
        if request.startswith("route "):
            _, name, limit, *urls = request.split()
            self.routes[address][name] = (urls, int(limit))
        return {}

    def get(self, url):
        address = url.split("/")[2].split(":")[0]
        if address in self.silent or url.rsplit("/", 1)[0] in self.silent:
            return None
        if url.endswith("/metrics"):
            return METRICS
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
def scaler(world, tmp_path, monkeypatch):
    for name in ("company", "deployments"):
        shutil.copy(EXAMPLES / f"{name}.example.yaml", tmp_path / f"{name}.yaml")
    monkeypatch.setattr(history, "measured_floors", lambda *_: {"chat-large": Floor(2, "test")})
    monkeypatch.setattr(history, "traffic", lambda *_: {"chat-large": Traffic([6.0] * 31, [0.0] * 31)})
    return Scaler(tmp_path, Observer(world.ask, world.get))


def set_mode(scaler, mode):
    file = scaler._config / "company.yaml"
    file.write_text(file.read_text().replace("mode: dry_run", f"mode: {mode}"))


def test_dry_run_logs_the_actions_once_and_takes_none(scaler, world):
    entry = scaler.round(NOW)
    assert [a["do"] for a in entry["actions"]] == ["start", "start"]
    assert world.requests == [] and scaler.round(NOW) is None


def test_act_starts_copies_and_pause_stops_every_action(scaler, world):
    set_mode(scaler, "act")
    scaler.round(NOW)
    assert world.requests == [
        ("gpu-a.internal", "start chat-large 1 0 9000"),
        ("gpu-b.internal", "start chat-large 1 0 9000"),
    ]
    world.requests.clear()
    file = scaler._config / "company.yaml"
    file.write_text(file.read_text().replace("mode: act", "mode: pause"))
    assert scaler.round(NOW) == {"mode": "pause"} and world.requests == []


def test_a_broken_settings_file_or_missing_metrics_never_stops_a_copy(scaler, world, monkeypatch):
    set_mode(scaler, "act")
    urls = [world.add("gpu-a.internal"), world.add("gpu-a.internal", 2, (1,), 9001), world.add("gpu-b.internal")]
    world.list_everywhere(*urls)
    scaler.round(NOW)

    def no_answer(*_):
        raise PrometheusError("no answer")

    monkeypatch.setattr(history, "traffic", no_answer)
    assert scaler.round(NOW)["metrics"] == "no answer"
    (scaler._config / "company.yaml").write_text("scaler: [")
    assert "no action" in scaler.round(NOW)
    assert not any("stop" in request for _, request in world.requests)


def test_the_list_goes_to_both_traefiks_even_when_one_is_down(scaler, world):
    set_mode(scaler, "act")
    world.add("gpu-a.internal")
    world.add("gpu-b.internal")
    world.silent.add("router-1.internal")
    [action] = scaler.round(NOW)["actions"]
    assert action["do"] == "setroute" and "router-1.internal" in action["error"]
    assert len(world.routes["router-2.internal"]["chat-large"][0]) == 2


def test_the_observer_reads_copies_requests_and_free_gpus(company, world):
    ready = world.add("gpu-a.internal", gpus=(0, 1))
    new = world.add("gpu-b.internal", age_minutes=2)
    world.add("gpu-b.internal", 2, (3,), 9001, state="stopped")
    world.list_everywhere(ready)
    world.silent.add(new)
    fleet = Observer(world.ask, world.get).fleet(company, NOW)
    assert [(c.state, c.in_progress) for c in fleet.copies] == [("ready", 3), ("starting", None), ("failed", 3)]
    assert fleet.free_gpus == {"gpu-a": (2, 3), "gpu-b": (1, 2)}
    assert fleet.routes[0]["chat-large"].urls == {ready} and fleet.routes[0]["chat-large"].limit == 24


def test_a_copy_and_a_machine_fail_only_after_three_missed_checks(company, world):
    silent, other = world.add("gpu-a.internal"), world.add("gpu-a.internal", 2, (1,), 9001)
    world.list_everywhere(silent, other)
    world.silent |= {silent, "gpu-b.internal"}
    observer = Observer(world.ask, world.get)
    seen = [observer.fleet(company, NOW) for _ in range(3)]
    assert [fleet.copies[0].state for fleet in seen] == ["ready", "ready", "failed"]
    assert [bool(fleet.unsure) for fleet in seen] == [True, True, False]


def test_a_copy_that_only_traefik_reaches_is_not_failed(company, world):
    url = world.add("gpu-a.internal")
    world.list_everywhere(url)
    world.silent, world.up = {url}, {url}
    observer = Observer(world.ask, world.get)
    assert [observer.fleet(company, NOW).copies[0].state for _ in range(4)] == ["ready"] * 4


@pytest.mark.parametrize("silent", [{"gpu-a.internal", "gpu-b.internal"}, {"router-1.internal", "router-2.internal"}])
def test_when_no_machine_or_no_traefik_answers_the_scaler_does_nothing(scaler, world, silent):
    set_mode(scaler, "act")
    world.silent = silent
    assert "no action" in scaler.round(NOW) and world.requests == []


def test_a_copy_is_new_only_when_its_own_model_answers(company, world, monkeypatch):
    world.add("gpu-a.internal")
    observer = Observer(world.ask, world.get)
    assert observer.fleet(company, NOW).copies[0].in_progress == 3
    monkeypatch.setattr("test_scaler_loop.METRICS", METRICS.replace("chat-large", "another-model"))
    assert observer.fleet(company, NOW).copies[0].in_progress is None


def test_a_gap_in_the_metrics_blocks_a_removal_but_not_an_addition():
    gap = [float("nan")]
    assert history.load([0.2] * 31).highest == 0.2
    assert history.load([0.2] * 10 + gap + [0.2] * 20).highest is None
    assert history.load([0.2] * 10 + gap + [2.0] * 20).now == 2.0
    assert history.load([0.2] * 28 + gap * 3).now is None
