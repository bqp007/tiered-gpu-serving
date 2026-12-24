"""The scaler from the first day on: scenarios in order, in the running lab, at the scaler's real pace of one round a
minute. See lab/README.md. One copy of chat-large serves 4 requests per second and 16 at once."""

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import LAB, STATE

NAME = "chat-large"
HAND_STARTED = "http://gpu-a:9050"


@pytest.fixture(scope="module", autouse=True)
def first_settings():
    for file in ("config/company.yaml", "config/deployments.yaml", "models/chat-large/compose.yaml"):
        (STATE / file).write_text((LAB / file).read_text())


@pytest.fixture(autouse=True)
def quiet_start(lab):
    """Each scenario begins with little traffic. What the users saw is checked in each one."""
    lab.traffic(chat_large=1)
    time.sleep(3)


def only_good_answers(lab, since: float) -> bool:
    answers = lab.answers(NAME, since)
    return bool(answers) and set(answers) == {200}


def balanced(lab, copies: int) -> bool:
    """So many copies run, all of them are in the copy list, and they are on both machines."""
    running = lab.running()
    machines = {place.split()[0] for place in running}
    return len(running) == copies and lab.listed("router-1") == lab.listed() == running and len(machines) == 2


def long_answers(lab, seconds: int) -> Callable[[], bool]:
    """Four requests that take so long. Call the result to wait for them: did all four arrive whole?"""
    code = f"""
import http.client, json
c = http.client.HTTPConnection("10.77.0.100", timeout={seconds} + 480)
body = json.dumps({{"stream": True, "hold_s": {seconds}}})
c.request("POST", "/v1/completions", body, {{"Host": "{NAME}.models.lab"}})
body = c.getresponse().read()
print("whole" if b"[DONE]" in body else "cut")
"""
    pool = ThreadPoolExecutor(4)
    answers = [pool.submit(lab.python, code) for _ in range(4)]
    time.sleep(2)
    return lambda: all(answer.result().strip() == "whole" for answer in answers)


def test_hand_started_copies_first_dry_run_then_act(lab):
    first = time.time()
    lab.set("config/company.yaml", "mode: act", "mode: dry_run")
    lab.wait("the scaler only looks", lambda: any(e.get("mode") == "dry_run" for e in lab.scaler_log(first)))
    for place in lab.copies():  # from before: the lab starts with the scaler on
        machine, gpu = place.split()
        lab.on(machine, "env", f"SSH_ORIGINAL_COMMAND=stop {NAME} {gpu}", "tgs-machine")
    environment = [f"TGS_{key}={value}" for key, value in
                   {"DEPLOYMENT": NAME, "VERSION": "0", "GPUS": "7", "PORT": "9050"}.items()]  # fmt: skip
    file = "/srv/models/chat-large/compose.yaml"
    lab.on("gpu-a", "sh", "-c", f"sed '/labels:/,$d' {file} > /tmp/by-hand.yaml")
    lab.on("gpu-a", "env", *environment, "docker", "compose", "-p", "by-hand", "-f", "/tmp/by-hand.yaml", "up", "-d")
    route = {"http": {
        "routers": {NAME: {"rule": f"Host(`{NAME}.models.lab`)", "service": NAME}},
        "services": {NAME: {"loadBalancer": {"servers": [{"url": HAND_STARTED}]}}},
    }}  # fmt: skip
    for router in ("router-1", "router-2"):
        lab.on(router, "sh", "-c", f"echo '{json.dumps(route)}' > /etc/traefik/routes/{NAME}.yaml")
    began = time.time()
    time.sleep(20)  # the hand-started copy starts
    lab.wait("the dry run logs what it would do", lambda: any(e.get("actions") for e in lab.scaler_log(began)))
    assert lab.running() == [] and lab.listed() == ["gpu-a:9050"]

    acting = time.time()
    lab.set("config/company.yaml", "mode: dry_run", "mode: act")
    lab.wait("two copies on two machines serve", lambda: balanced(lab, 2))
    assert only_good_answers(lab, acting)
    lab.on("gpu-a", "docker", "compose", "-p", "by-hand", "-f", "/tmp/by-hand.yaml", "down", check=False)


def test_traffic_grows_then_falls_while_long_answers_continue(lab):
    began = time.time()
    lab.traffic(chat_large=7)  # 7 / 4 = 1.75 copies' worth, at 70% load: 3 copies
    lab.wait("three copies serve", lambda: len(lab.running()) == 3 and lab.listed() == lab.running(), minutes=5)
    lab.traffic(chat_large=10)  # 2.5 copies' worth: 4 copies
    lab.wait("four copies serve", lambda: balanced(lab, 4), minutes=5)
    # Long answers start, then the traffic falls. They are work too: more of them would keep a copy in use.
    all_whole = long_answers(lab, seconds=420)
    lab.traffic(chat_large=0.5)
    fallen = time.time()
    lab.wait("a copy leaves the copy list", lambda: len(lab.listed()) < 4, minutes=8)
    assert len(lab.running()) == 4  # it still works on its long answer
    assert all_whole()
    lab.wait("two copies are left", lambda: balanced(lab, 2), minutes=12)
    assert only_good_answers(lab, fallen)
    assert set(lab.answers(NAME, began)) <= {200, 429}  # requests come at random: a few can be too many at once


def test_more_requests_at_once_than_the_copies_can_take_get_429(lab):
    answers = lab.python("""
import collections, http.client, json, threading
seen = collections.Counter()
def ask():
    c = http.client.HTTPConnection("10.77.0.100", timeout=60)
    c.request("POST", "/v1/completions", json.dumps({"hold_s": 3}), {"Host": "chat-large.models.lab"})
    seen[c.getresponse().status] += 1
threads = [threading.Thread(target=ask) for _ in range(60)]
[t.start() for t in threads]; [t.join() for t in threads]
print(json.dumps(seen))
""")
    seen = json.loads(answers)
    assert set(seen) == {"200", "429"} and 16 <= seen["200"] <= 32, seen  # two copies, 16 at once each


def test_a_crashed_copy_is_replaced(lab):
    began, place = time.time(), lab.running()[0]
    machine, gpu = place.split()
    lab.on(machine, "docker", "kill", f"tgs-{NAME}-{gpu}-vllm-1")
    lab.wait("two copies serve again", lambda: len(lab.running()) == 2 and balanced(lab, 2))
    errors = {status: n for status, n in lab.answers(NAME, began).items() if status != 200}
    print(f"\n    errors: {errors}", end="")
    assert sum(errors.values()) <= 6  # the ones on the copy, and those before Traefik's next health check


def test_a_copy_that_hangs_is_replaced(lab):
    began, place = time.time(), lab.running()[0]
    machine, gpu = place.split()
    lab.on(machine, "docker", "pause", f"tgs-{NAME}-{gpu}-vllm-1")
    lab.wait(
        "Traefik sends nothing to it", lambda: "DOWN" in lab.on("router-1", "curl", "-s", "localhost:8080/api/rawdata")
    )
    settled = time.time()
    lab.wait("two copies serve again", lambda: balanced(lab, 2) and "paused" not in states(lab), minutes=7)
    assert only_good_answers(lab, settled)
    print(f"\n    until Traefik saw it: {dict(lab.answers(NAME, began) - lab.answers(NAME, settled))}", end="")


def states(lab) -> str:
    return "".join(lab.on(m, "docker", "ps", "-a", "--format", "{{.State}}") for m in ("gpu-a", "gpu-b"))


def test_a_machine_fails_and_comes_back(lab):
    lab.compose("kill", "gpu-b")
    failed = time.time()
    lab.wait("two copies serve on the machine that is left", lambda: len(lab.running()) == 2 and serving_on_a(lab), 8)
    settled = time.time()
    lab.compose("start", "gpu-b")
    lab.wait("copies serve on both machines again", lambda: balanced(lab, 2), minutes=12)
    assert only_good_answers(lab, settled)
    print(
        f"\n    errors after the failure: { {k: v for k, v in lab.answers(NAME, failed).items() if k != 200} }", end=""
    )


def serving_on_a(lab) -> bool:
    """The dead address has left the list: it would get requests after each change of the list."""
    running = lab.running()
    return lab.listed() == running and all(place.startswith("gpu-a") for place in running)


def test_without_prometheus_all_copies_keep_serving(lab):
    began = time.time()
    before = lab.running()
    lab.compose("stop", "prometheus")
    lab.wait("the scaler says so", lambda: any("metrics" in e for e in lab.scaler_log(began)))
    time.sleep(60)
    assert lab.running() == before and only_good_answers(lab, began)
    lab.compose("start", "prometheus")


def test_the_second_router_takes_over_and_keeps_the_address(lab):
    began = time.time()
    [first] = [number for number in (1, 2) if "10.77.0.100/" in lab.on(f"router-{number}", "ip", "address")]
    lab.compose("stop", "-t", "1", f"traefik-{first}")
    time.sleep(10)
    moved = time.time()
    time.sleep(70)  # a round of the scaler with one Traefik
    assert only_good_answers(lab, moved)
    lab.traffic(chat_large=7)  # the copy list still changes
    lab.wait("a third copy serves through it", lambda: len(lab.listed()) >= 3)
    print(f"\n    during the change: {dict(lab.answers(NAME, began) - lab.answers(NAME, moved))}", end="")
    all_whole, returned = long_answers(lab, seconds=40), time.time()
    lab.compose("start", f"traefik-{first}")  # it comes back while requests are in progress
    lab.wait("both copy lists are the same", lambda: lab.listed("router-1") == lab.listed())
    assert all_whole() and only_good_answers(lab, returned)
    assert set(lab.answers(NAME, moved)) <= {200, 429}  # 429: too many at once for two copies


def test_a_restarted_scaler_goes_on_from_what_runs(lab):
    lab.traffic(chat_large=9)
    lab.wait("a copy starts", lambda: len(lab.running()) > len(lab.listed()))
    lab.compose("kill", "scaler")
    lab.compose("start", "scaler")
    lab.wait("four copies serve", lambda: balanced(lab, 4))
    time.sleep(65)
    assert len(lab.running()) == 4  # none twice


def test_wrong_settings_and_the_kill_switch_change_nothing(lab):
    began, before = time.time(), lab.running()
    lab.set("config/company.yaml", "mode: act", "mode: atc")
    lab.wait("the scaler names the error", lambda: any("atc" in str(e.get("no action")) for e in lab.scaler_log(began)))
    lab.set("config/company.yaml", "mode: atc", "mode: pause")
    lab.wait("it is paused", lambda: any(e.get("mode") == "pause" for e in lab.scaler_log(began)))
    lab.on("gpu-a", "docker", "kill", f"tgs-{NAME}-{before[0].split()[1]}-vllm-1")
    time.sleep(70)
    assert len(lab.running()) == len(before) - 1  # paused: it does not even replace a copy
    lab.set("config/company.yaml", "mode: pause", "mode: act")
    lab.wait("two copies serve", lambda: balanced(lab, 2), minutes=12)


def test_a_new_version_replaces_the_copies_without_an_error(lab):
    began = time.time()
    lab.set("models/chat-large/compose.yaml", "Qwen/Qwen3-32B", "Qwen/Qwen3-32B-v2")
    lab.wait("both copies have the new version", lambda: versions(lab) == ["Qwen/Qwen3-32B-v2"] * 2, minutes=10)
    assert balanced(lab, 2) and only_good_answers(lab, began)


def versions(lab) -> list[str]:
    command = "docker ps -q | xargs -r docker inspect --format '{{index .Config.Cmd 1}}'"
    return [line for machine in ("gpu-a", "gpu-b") for line in lab.on(machine, "sh", "-c", command).split()]


def test_a_new_version_that_does_not_start_never_replaces_a_good_copy(lab):
    began = time.time()
    lab.set("models/chat-large/compose.yaml", 'FAKE_START_S: "15"', 'FAKE_START_S: "none"')
    lab.wait("a copy with it has failed", lambda: "exited" in states(lab))
    time.sleep(130)
    assert len(lab.listed()) == 2 and only_good_answers(lab, began)
    lab.set("models/chat-large/compose.yaml", 'FAKE_START_S: "none"', 'FAKE_START_S: "15"')
    lab.wait("the good version runs on two copies", lambda: balanced(lab, 2), minutes=8)
    assert only_good_answers(lab, began)


def test_a_broken_gpu_and_one_that_someone_else_uses_are_left_out(lab):
    free = [f"{m} {gpu}" for m in ("gpu-a", "gpu-b") for gpu in range(3) if f"{m} {gpu}" not in lab.running()]
    broken, used = free[0], free[-1]
    (STATE / f"broken-{broken.replace(' ', '-')}").touch()
    (STATE / f"used-{used.replace(' ', '-')}").touch()
    began = time.time()
    lab.traffic(chat_large=10)  # four copies, on the four GPUs that are left
    lab.wait("four copies serve", lambda: len(lab.listed()) == 4 and balanced(lab, 4), minutes=8)
    assert not {broken, used} & set(lab.running())
    assert set(lab.answers(NAME, began)) <= {200, 429}  # 429: more than two copies can take
    for file in STATE.glob("broken-*"):
        file.unlink()
    for file in STATE.glob("used-*"):
        file.unlink()


def test_a_planned_floor_holds_copies_before_the_traffic_comes(lab):
    lab.wait("two copies are left from before", lambda: balanced(lab, 2), minutes=12)
    now = time.time()
    start, end = (time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now + s)) for s in (60, 240))
    planned = f"priority: 1\n    planned_floors: [{{copies: 4, start: {start}, end: {end}}}]\n"
    lab.set("config/deployments.yaml", "priority: 1\n", planned)
    lab.wait("four copies serve", lambda: balanced(lab, 4))
    lab.wait("after its end, two are left", lambda: balanced(lab, 2), minutes=14)
    assert only_good_answers(lab, now)


def test_the_floor_is_learned_from_the_traffic_of_the_past(lab):
    lab.wait("two copies are left from before", lambda: balanced(lab, 2), minutes=12)
    lab.set("config/company.yaml", "history_days: 0", "history_days: 1")
    lab.compose("restart", "scaler")  # it measures the floor when it starts, and then each week
    lab.wait("enough copies stay for the fastest rise it saw", lambda: len(lab.running()) >= 4, minutes=5)
    lab.set("config/company.yaml", "history_days: 1", "history_days: 0")
    lab.compose("restart", "scaler")
    lab.wait("without that history, two are left", lambda: balanced(lab, 2), minutes=12)
