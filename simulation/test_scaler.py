"""The scaler from the first day on: scenarios in order, in the running simulation, at the scaler's real pace of one
round a minute. See simulation/README.md. One copy of chat-large serves 4 requests per second, 8 at once."""

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import SIMULATION, STATE, container

NAME = "chat-large"


@pytest.fixture(scope="module", autouse=True)
def first_settings(simulation):
    for file in ("company.yaml", "deployments.yaml"):
        (STATE / "settings" / file).write_text((SIMULATION / "settings" / file).read_text())
    simulation.copy_files()


@pytest.fixture(autouse=True)
def quiet_start(simulation):
    """Each scenario begins with little traffic. What the users saw is checked in each one."""
    simulation.traffic(chat_large=1)
    time.sleep(3)


def balanced(simulation, copies: int) -> bool:
    """So many copies run, all of them are in the route, and they are on both machines."""
    running = simulation.running()
    machines = {place.split(":")[0] for place in running}
    return (
        len(running) == copies
        and simulation.routed(router="router-1") == simulation.routed() == running
        and len(machines) == 2
    )


def long_answers(simulation, seconds: int) -> Callable[[], bool]:
    """Four requests that take so long. Call the result to wait for them: did all four arrive whole?"""
    answers = ThreadPoolExecutor(1).submit(simulation.burst, NAME, 4, hold_s=seconds)
    time.sleep(2)
    return lambda: answers.result() == {200: 4}


def test_a_copy_started_by_hand_serves_until_those_of_the_scaler_do(simulation):
    first = time.time()
    simulation.edit("company.yaml", "mode: act", "mode: dry_run")
    simulation.wait(
        "the scaler only looks", lambda: any(e.get("mode") == "dry_run" for e in simulation.scaler_log(first))
    )
    for place in simulation.copies():  # from before: the simulation starts with the scaler on
        machine, port = place.split(":")
        simulation.on(machine, "env", f"SSH_ORIGINAL_COMMAND=stop {NAME} {(int(port) - 9000) // 10}", "tgs-machine")
    vllm = ["serve", "Qwen/Qwen3-32B", "--served-model-name", NAME, "--port", "8000"]
    options = ["--name", "by-hand", "-p", "9050:8000", "-e", "FAKE_VLLM_DIR=/tmp", "--entrypoint", "vllm"]
    simulation.on("gpu-a", "docker", "run", "-d", *options, "tgs-gpu:v1", *vllm)
    for router in ("router-1", "router-2"):
        simulation.on(router, "env", f"SSH_ORIGINAL_COMMAND=route {NAME} http://gpu-a:9050", "tgs-machine")
    simulation.wait(
        "the dry run logs what it would do", lambda: any(e.get("actions") for e in simulation.scaler_log(first))
    )
    time.sleep(60)
    assert simulation.running() == [] and simulation.routed() == ["gpu-a:9050"]

    acting = time.time()
    simulation.edit("company.yaml", "mode: dry_run", "mode: act")
    simulation.wait("two copies on two machines serve", lambda: balanced(simulation, 2))
    assert simulation.only_good_answers(NAME, acting)
    simulation.on("gpu-a", "docker", "rm", "-f", "by-hand")


def test_traffic_grows_then_falls_while_long_answers_continue(simulation):
    began = time.time()
    simulation.traffic(chat_large=7)  # 7 / 4 = 1.75 copies' worth, at 70% load: 3 copies
    simulation.wait(
        "three copies serve",
        lambda: len(simulation.running()) == 3 and simulation.routed() == simulation.running(),
        minutes=5,
    )
    simulation.traffic(chat_large=10)  # 2.5 copies' worth: 4 copies
    simulation.wait("four copies serve", lambda: balanced(simulation, 4), minutes=5)
    # Long answers start, then the traffic falls. They are work too: more of them would keep a copy in use.
    all_whole = long_answers(simulation, seconds=420)
    simulation.traffic(chat_large=0.5)
    fallen = time.time()
    simulation.wait("a copy leaves the route", lambda: len(simulation.routed()) < 4, minutes=8)
    assert len(simulation.running()) == 4  # it still works on its long answer
    assert all_whole()
    simulation.wait("two copies are left", lambda: balanced(simulation, 2), minutes=12)
    assert simulation.only_good_answers(NAME, fallen)
    assert set(simulation.answers(NAME, began)) <= {200, 429}  # requests come at random: a few can be too many at once


def test_far_more_requests_than_the_copies_can_serve_get_429_and_wait_for_nothing(simulation):
    began = time.time()
    simulation.traffic(chat_large=20)  # two copies serve 8
    time.sleep(30)
    simulation.traffic(chat_large=0.5)
    time.sleep(15)
    answers = simulation.answers(NAME, began)
    print(f"\n    answers: {dict(answers)}, longest wait {longest_wait(simulation, began):.1f} s", end="")
    assert answers.keys() == {200, 429} and longest_wait(simulation, began) < 12  # 5 s accepted, and some that queued
    simulation.wait("two copies are left", lambda: balanced(simulation, 2), minutes=15)


def test_a_crashed_copy_is_replaced(simulation):
    began, place = time.time(), simulation.running()[0]
    simulation.on(place.split(":")[0], "docker", "kill", container(place))
    simulation.wait("two copies serve again", lambda: balanced(simulation, 2))
    errors = {status: n for status, n in simulation.answers(NAME, began).items() if status != 200}
    print(f"\n    errors: {errors}", end="")
    assert set(errors) <= {"cut"} and sum(errors.values()) <= 4  # answers that had begun on the copy


def test_a_copy_whose_engine_freezes_loses_no_waiting_request(simulation):
    """tgs-gpu finds it, the router asks the other copy, and tgs-gpu starts the server again: the copy stays."""
    before = simulation.running()
    fault = STATE / before[0].split(":")[0] / f"{NAME}.frozen"
    began = time.time()
    fault.touch()
    time.sleep(20)
    fault.unlink()
    time.sleep(40)
    answers = simulation.answers(NAME, began)
    print(f"\n    answers: {dict(answers)}, longest wait {longest_wait(simulation, began):.1f} s", end="")
    assert set(answers) <= {200, "cut"} and answers["cut"] <= 4 and longest_wait(simulation, began) < 10
    assert simulation.running() == before
    simulation.wait("both copies serve", lambda: simulation.only_good_answers(NAME, time.time() - 10))


def longest_wait(simulation, since: float) -> float:
    return max(r["first_s"] for r in simulation.requests(NAME, since) if r["status"] == 200)


def test_a_copy_that_hangs_is_replaced(simulation):
    began, place = time.time(), simulation.running()[0]
    simulation.on(place.split(":")[0], "docker", "pause", container(place))
    simulation.wait(
        "Traefik sends nothing to it",
        lambda: "DOWN" in simulation.on("router-1", "curl", "-s", "localhost:8080/api/rawdata"),
    )
    settled = time.time()
    simulation.wait(
        "two copies serve again", lambda: balanced(simulation, 2) and "paused" not in states(simulation), minutes=9
    )
    assert simulation.only_good_answers(NAME, settled)
    print(
        f"\n    until Traefik saw it: {dict(simulation.answers(NAME, began) - simulation.answers(NAME, settled))}",
        end="",
    )


def states(simulation) -> str:
    return "".join(simulation.on(m, "docker", "ps", "-a", "--format", "{{.State}}") for m in ("gpu-a", "gpu-b"))


def test_a_machine_fails_and_comes_back(simulation):
    simulation.compose("kill", "gpu-b")
    failed = time.time()
    simulation.wait(
        "two copies serve on the machine that is left",
        lambda: len(simulation.running()) == 2 and serving_on_a(simulation),
        8,
    )
    settled = time.time()
    simulation.compose("start", "gpu-b")
    simulation.wait("copies serve on both machines again", lambda: balanced(simulation, 2), minutes=12)
    assert simulation.only_good_answers(NAME, settled)
    print(
        f"\n    errors after the failure: { {k: v for k, v in simulation.answers(NAME, failed).items() if k != 200} }",
        end="",
    )


def serving_on_a(simulation) -> bool:
    """The dead address has left the route: it would get requests after each change of the route."""
    running = simulation.running()
    return simulation.routed() == running and all(place.startswith("gpu-a") for place in running)


def test_without_prometheus_all_copies_keep_serving(simulation):
    began = time.time()
    before = simulation.running()
    simulation.compose("stop", "prometheus")
    simulation.wait("the scaler says so", lambda: any("metrics" in e for e in simulation.scaler_log(began)))
    time.sleep(60)
    assert simulation.running() == before and simulation.only_good_answers(NAME, began)
    simulation.compose("start", "prometheus")


def test_the_second_router_takes_over_and_keeps_the_address(simulation):
    began = time.time()
    [first] = [number for number in (1, 2) if "10.77.0.100/" in simulation.on(f"router-{number}", "ip", "address")]
    simulation.compose("stop", "-t", "1", f"traefik-{first}")
    time.sleep(10)
    moved = time.time()
    time.sleep(70)  # a round of the scaler with one Traefik
    assert simulation.only_good_answers(NAME, moved)
    simulation.traffic(chat_large=7)  # the route still changes
    simulation.wait("a third copy serves through it", lambda: len(simulation.routed()) >= 3)
    print(f"\n    during the change: {dict(simulation.answers(NAME, began) - simulation.answers(NAME, moved))}", end="")
    all_whole, returned = long_answers(simulation, seconds=40), time.time()
    simulation.compose("start", f"traefik-{first}")  # it comes back while requests are in progress
    simulation.wait("both routes are the same", lambda: simulation.routed(router="router-1") == simulation.routed())
    assert all_whole() and simulation.only_good_answers(NAME, returned)
    assert set(simulation.answers(NAME, moved)) <= {200, 429}  # 429: too many at once for two copies


def test_a_restarted_scaler_goes_on_from_what_runs(simulation):
    simulation.traffic(chat_large=9)
    simulation.wait("a copy starts", lambda: len(simulation.running()) > len(simulation.routed()))
    simulation.compose("kill", "scaler")
    simulation.compose("start", "scaler")
    simulation.wait("four copies serve", lambda: balanced(simulation, 4))
    time.sleep(65)
    assert len(simulation.running()) == 4  # none twice


def test_wrong_settings_and_the_kill_switch_change_nothing(simulation):
    began, before = time.time(), simulation.running()
    settings = STATE / "settings/company.yaml"
    settings.write_text(settings.read_text().replace("mode: act", "mode: atc"))  # `tgs files` would refuse it
    simulation.wait(
        "the scaler names the error",
        lambda: any("atc" in str(e.get("no action")) for e in simulation.scaler_log(began)),
    )
    settings.write_text(settings.read_text().replace("mode: atc", "mode: pause"))
    simulation.wait("it is paused", lambda: any(e.get("mode") == "pause" for e in simulation.scaler_log(began)))
    simulation.on(before[0].split(":")[0], "docker", "kill", container(before[0]))
    time.sleep(70)
    assert len(simulation.running()) == len(before) - 1  # paused: it does not even replace a copy
    simulation.edit("company.yaml", "mode: pause", "mode: act")
    simulation.wait("two copies serve", lambda: balanced(simulation, 2), minutes=12)


def test_a_new_version_replaces_the_copies_without_an_error(simulation):
    began, old = time.time(), versions(simulation)
    simulation.edit("deployments.yaml", "Qwen/Qwen3-32B", "Qwen/Qwen3-32B-v2")
    simulation.wait(
        "both copies are new", lambda: len(new := versions(simulation)) == 2 and not {*new} & {*old}, minutes=10
    )
    assert balanced(simulation, 2) and simulation.only_good_answers(NAME, began)


def versions(simulation) -> list[str]:
    """Of each copy."""
    command = ["docker", "ps", "--filter", f"label=tgs.deployment={NAME}", "--format", '{{.Label "tgs.version"}}']
    return [version for machine in ("gpu-a", "gpu-b") for version in simulation.on(machine, *command).split()]


def test_a_new_version_that_does_not_start_never_replaces_a_good_copy(simulation):
    began = time.time()
    simulation.edit("deployments.yaml", "Qwen/Qwen3-32B-v2", "Qwen/Qwen3-32B-broken")
    simulation.wait(
        "a copy with it has failed", lambda: "failed its checks" in str(simulation.scaler_log(began)), minutes=7
    )
    time.sleep(60)
    assert len(simulation.routed()) == 2 and simulation.only_good_answers(NAME, began)
    simulation.edit("deployments.yaml", "Qwen/Qwen3-32B-broken", "Qwen/Qwen3-32B-v2")
    simulation.wait("the good version runs on two copies", lambda: balanced(simulation, 2), minutes=8)
    assert simulation.only_good_answers(NAME, began)


def test_a_broken_gpu_and_one_that_someone_else_uses_are_left_out(simulation):
    places = [(machine, gpu) for machine in ("gpu-a", "gpu-b") for gpu in range(3)]
    free = [(machine, gpu) for machine, gpu in places if f"{machine}:{9000 + 10 * gpu}" not in simulation.running()]
    faults = [STATE / free[0][0] / f"broken-{free[0][1]}", STATE / free[-1][0] / f"used-{free[-1][1]}"]
    left_out = {f"{machine}:{9000 + 10 * gpu}" for machine, gpu in (free[0], free[-1])}
    for fault in faults:
        fault.touch()
    began = time.time()
    simulation.traffic(chat_large=10)  # four copies, on the four GPUs that are left
    simulation.wait("four copies serve", lambda: len(simulation.routed()) == 4 and balanced(simulation, 4), minutes=15)
    assert not left_out & set(simulation.running())
    simulation.wait(
        "each request has its answer",
        lambda: set(simulation.answers(NAME, began)) <= {200, 429},  # 429: more than two copies can take
        minutes=1,
    )
    for fault in faults:
        fault.unlink()


def test_all_planned_copies_run_until_the_history_is_measured(simulation):
    simulation.wait("two copies are left from before", lambda: balanced(simulation, 2), minutes=12)
    simulation.edit("company.yaml", "history_days: 0", "history_days: 1")
    simulation.wait("it is new, so all four run", lambda: balanced(simulation, 4), minutes=5)
    time.sleep(240)
    assert balanced(simulation, 4)  # however little traffic there is
    simulation.edit("company.yaml", "history_days: 1", "history_days: 0")
    simulation.wait("two are left", lambda: balanced(simulation, 2), minutes=12)
