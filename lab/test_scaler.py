"""The scaler from the first day on: scenarios in order, in the running lab, at the scaler's real pace of one round a
minute. See lab/README.md. One copy of chat-large serves 4 requests per second and 16 at once."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import LAB, STATE, container

NAME = "chat-large"


@pytest.fixture(scope="module", autouse=True)
def first_settings(lab):
    for file in ("company.yaml", "deployments.yaml"):
        (STATE / "config" / file).write_text((LAB / "config" / file).read_text())
    lab.copy_files()


@pytest.fixture(autouse=True)
def quiet_start(lab):
    """Each scenario begins with little traffic. What the users saw is checked in each one."""
    lab.traffic(chat_large=1)
    time.sleep(3)


def balanced(lab, copies: int) -> bool:
    """So many copies run, all of them are in the route, and they are on both machines."""
    running = lab.running()
    machines = {place.split(":")[0] for place in running}
    return len(running) == copies and lab.routed(router="router-1") == lab.routed() == running and len(machines) == 2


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


def test_a_copy_started_by_hand_serves_until_those_of_the_scaler_do(lab):
    first = time.time()
    lab.set("company.yaml", "mode: act", "mode: dry_run")
    lab.wait("the scaler only looks", lambda: any(e.get("mode") == "dry_run" for e in lab.scaler_log(first)))
    for place in lab.copies():  # from before: the lab starts with the scaler on
        machine, port = place.split(":")
        lab.on(machine, "env", f"SSH_ORIGINAL_COMMAND=stop {NAME} {(int(port) - 9000) // 10}", "tgs-machine")
    vllm = ["serve", "Qwen/Qwen3-32B", "--served-model-name", NAME, "--port", "8000"]
    options = ["--name", "by-hand", "-p", "9050:8000", "-e", "FAKE_VLLM_DIR=/tmp", "--entrypoint", "vllm"]
    lab.on("gpu-a", "docker", "run", "-d", *options, "tgs-gpu:v1", *vllm)
    for router in ("router-1", "router-2"):
        lab.on(router, "env", f"SSH_ORIGINAL_COMMAND=route {NAME} 16 http://gpu-a:9050", "tgs-machine")
    lab.wait("the dry run logs what it would do", lambda: any(e.get("actions") for e in lab.scaler_log(first)))
    time.sleep(60)
    assert lab.running() == [] and lab.routed() == ["gpu-a:9050"]

    acting = time.time()
    lab.set("company.yaml", "mode: dry_run", "mode: act")
    lab.wait("two copies on two machines serve", lambda: balanced(lab, 2))
    assert lab.only_good_answers(NAME, acting)
    lab.on("gpu-a", "docker", "rm", "-f", "by-hand")


def test_traffic_grows_then_falls_while_long_answers_continue(lab):
    began = time.time()
    lab.traffic(chat_large=7)  # 7 / 4 = 1.75 copies' worth, at 70% load: 3 copies
    lab.wait("three copies serve", lambda: len(lab.running()) == 3 and lab.routed() == lab.running(), minutes=5)
    lab.traffic(chat_large=10)  # 2.5 copies' worth: 4 copies
    lab.wait("four copies serve", lambda: balanced(lab, 4), minutes=5)
    # Long answers start, then the traffic falls. They are work too: more of them would keep a copy in use.
    all_whole = long_answers(lab, seconds=420)
    lab.traffic(chat_large=0.5)
    fallen = time.time()
    lab.wait("a copy leaves the route", lambda: len(lab.routed()) < 4, minutes=8)
    assert len(lab.running()) == 4  # it still works on its long answer
    assert all_whole()
    lab.wait("two copies are left", lambda: balanced(lab, 2), minutes=12)
    assert lab.only_good_answers(NAME, fallen)
    assert set(lab.answers(NAME, began)) <= {200, 429}  # requests come at random: a few can be too many at once


def test_more_requests_at_once_than_the_copies_can_take_get_429(lab):
    seen = lab.burst(NAME, 60, hold_s=3)
    assert set(seen) == {200, 429} and 16 <= seen[200] <= 32, seen  # two copies, 16 at once each


def test_a_crashed_copy_is_replaced(lab):
    began, place = time.time(), lab.running()[0]
    lab.on(place.split(":")[0], "docker", "kill", container(place))
    # The burst of the scenario before can have added a third copy, which leaves after some minutes.
    lab.wait("two copies serve again", lambda: balanced(lab, 2), minutes=7)
    errors = {status: n for status, n in lab.answers(NAME, began).items() if status != 200}
    print(f"\n    errors: {errors}", end="")
    assert set(errors) <= {"cut"} and sum(errors.values()) <= 4  # answers that had begun on the copy


def test_a_copy_whose_engine_freezes_loses_no_waiting_request(lab):
    """tgs-gpu finds it, the router asks the other copy, and tgs-gpu starts the server again: the copy stays."""
    before = lab.running()
    fault = STATE / before[0].split(":")[0] / f"{NAME}.frozen"
    began = time.time()
    fault.touch()
    time.sleep(20)
    fault.unlink()
    time.sleep(40)
    answers = lab.answers(NAME, began)
    print(f"\n    answers: {dict(answers)}, longest wait {longest_wait(lab, began):.1f} s", end="")
    assert set(answers) <= {200, "cut"} and answers["cut"] <= 4 and longest_wait(lab, began) < 10
    assert lab.running() == before
    lab.wait("both copies serve", lambda: lab.only_good_answers(NAME, time.time() - 10))


def longest_wait(lab, since: float) -> float:
    return max(r["first_s"] for r in lab.requests(NAME, since) if r["status"] == 200)


def test_a_copy_that_hangs_is_replaced(lab):
    began, place = time.time(), lab.running()[0]
    lab.on(place.split(":")[0], "docker", "pause", container(place))
    lab.wait(
        "Traefik sends nothing to it", lambda: "DOWN" in lab.on("router-1", "curl", "-s", "localhost:8080/api/rawdata")
    )
    settled = time.time()
    lab.wait("two copies serve again", lambda: balanced(lab, 2) and "paused" not in states(lab), minutes=9)
    assert lab.only_good_answers(NAME, settled)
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
    assert lab.only_good_answers(NAME, settled)
    print(
        f"\n    errors after the failure: { {k: v for k, v in lab.answers(NAME, failed).items() if k != 200} }", end=""
    )


def serving_on_a(lab) -> bool:
    """The dead address has left the route: it would get requests after each change of the route."""
    running = lab.running()
    return lab.routed() == running and all(place.startswith("gpu-a") for place in running)


def test_without_prometheus_all_copies_keep_serving(lab):
    began = time.time()
    before = lab.running()
    lab.compose("stop", "prometheus")
    lab.wait("the scaler says so", lambda: any("metrics" in e for e in lab.scaler_log(began)))
    time.sleep(60)
    assert lab.running() == before and lab.only_good_answers(NAME, began)
    lab.compose("start", "prometheus")


def test_the_second_router_takes_over_and_keeps_the_address(lab):
    began = time.time()
    [first] = [number for number in (1, 2) if "10.77.0.100/" in lab.on(f"router-{number}", "ip", "address")]
    lab.compose("stop", "-t", "1", f"traefik-{first}")
    time.sleep(10)
    moved = time.time()
    time.sleep(70)  # a round of the scaler with one Traefik
    assert lab.only_good_answers(NAME, moved)
    lab.traffic(chat_large=7)  # the route still changes
    lab.wait("a third copy serves through it", lambda: len(lab.routed()) >= 3)
    print(f"\n    during the change: {dict(lab.answers(NAME, began) - lab.answers(NAME, moved))}", end="")
    all_whole, returned = long_answers(lab, seconds=40), time.time()
    lab.compose("start", f"traefik-{first}")  # it comes back while requests are in progress
    lab.wait("both routes are the same", lambda: lab.routed(router="router-1") == lab.routed())
    assert all_whole() and lab.only_good_answers(NAME, returned)
    assert set(lab.answers(NAME, moved)) <= {200, 429}  # 429: too many at once for two copies


def test_a_restarted_scaler_goes_on_from_what_runs(lab):
    lab.traffic(chat_large=9)
    lab.wait("a copy starts", lambda: len(lab.running()) > len(lab.routed()))
    lab.compose("kill", "scaler")
    lab.compose("start", "scaler")
    lab.wait("four copies serve", lambda: balanced(lab, 4))
    time.sleep(65)
    assert len(lab.running()) == 4  # none twice


def test_wrong_settings_and_the_kill_switch_change_nothing(lab):
    began, before = time.time(), lab.running()
    settings = STATE / "config/company.yaml"
    settings.write_text(settings.read_text().replace("mode: act", "mode: atc"))  # `tgs files` would refuse it
    lab.wait("the scaler names the error", lambda: any("atc" in str(e.get("no action")) for e in lab.scaler_log(began)))
    settings.write_text(settings.read_text().replace("mode: atc", "mode: pause"))
    lab.wait("it is paused", lambda: any(e.get("mode") == "pause" for e in lab.scaler_log(began)))
    lab.on(before[0].split(":")[0], "docker", "kill", container(before[0]))
    time.sleep(70)
    assert len(lab.running()) == len(before) - 1  # paused: it does not even replace a copy
    lab.set("company.yaml", "mode: pause", "mode: act")
    lab.wait("two copies serve", lambda: balanced(lab, 2), minutes=12)


def test_a_new_version_replaces_the_copies_without_an_error(lab):
    began, old = time.time(), versions(lab)
    lab.set("deployments.yaml", "Qwen/Qwen3-32B", "Qwen/Qwen3-32B-v2")
    lab.wait("both copies are new", lambda: len(new := versions(lab)) == 2 and not {*new} & {*old}, minutes=10)
    assert balanced(lab, 2) and lab.only_good_answers(NAME, began)


def versions(lab) -> list[str]:
    """Of each copy."""
    command = ["docker", "ps", "--filter", f"label=tgs.deployment={NAME}", "--format", '{{.Label "tgs.version"}}']
    return [version for machine in ("gpu-a", "gpu-b") for version in lab.on(machine, *command).split()]


def test_a_new_version_that_does_not_start_never_replaces_a_good_copy(lab):
    began = time.time()
    lab.set("deployments.yaml", "Qwen/Qwen3-32B-v2", "Qwen/Qwen3-32B-broken")
    lab.wait("a copy with it has failed", lambda: "failed its checks" in str(lab.scaler_log(began)), minutes=7)
    time.sleep(60)
    assert len(lab.routed()) == 2 and lab.only_good_answers(NAME, began)
    lab.set("deployments.yaml", "Qwen/Qwen3-32B-broken", "Qwen/Qwen3-32B-v2")
    lab.wait("the good version runs on two copies", lambda: balanced(lab, 2), minutes=8)
    assert lab.only_good_answers(NAME, began)


def test_a_broken_gpu_and_one_that_someone_else_uses_are_left_out(lab):
    places = [(machine, gpu) for machine in ("gpu-a", "gpu-b") for gpu in range(3)]
    free = [(machine, gpu) for machine, gpu in places if f"{machine}:{9000 + 10 * gpu}" not in lab.running()]
    faults = [STATE / free[0][0] / f"broken-{free[0][1]}", STATE / free[-1][0] / f"used-{free[-1][1]}"]
    left_out = {f"{machine}:{9000 + 10 * gpu}" for machine, gpu in (free[0], free[-1])}
    for fault in faults:
        fault.touch()
    began = time.time()
    lab.traffic(chat_large=10)  # four copies, on the four GPUs that are left
    lab.wait("four copies serve", lambda: len(lab.routed()) == 4 and balanced(lab, 4), minutes=15)
    assert not left_out & set(lab.running())
    assert set(lab.answers(NAME, began)) <= {200, 429}  # 429: more than two copies can take
    for fault in faults:
        fault.unlink()


def test_the_floor_is_learned_from_the_traffic_of_the_past(lab):
    lab.wait("two copies are left from before", lambda: balanced(lab, 2), minutes=12)
    lab.set("company.yaml", "history_days: 0", "history_days: 1")
    lab.compose("restart", "scaler")  # it measures the floor when it starts, and then each week
    lab.wait("enough copies stay for the fastest rise it saw", lambda: len(lab.running()) >= 4, minutes=5)
    lab.set("company.yaml", "history_days: 1", "history_days: 0")
    lab.compose("restart", "scaler")
    lab.wait("without that history, two are left", lambda: balanced(lab, 2), minutes=12)
