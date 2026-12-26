"""What can fail around the four copies of chat-large, in the running simulation. The scaler repairs it at its real
pace. See simulation/README.md."""

import time

import pytest
from conftest import STATE, container

NAME = "chat-large"
pytestmark = pytest.mark.usefixtures("first_settings", "quiet_start")


@pytest.fixture(autouse=True, scope="module")
def no_outage_accepted(simulation, first_settings):
    """The copies stay on two machines. And docs-large is not there, so each machine has a free GPU."""
    old = "outage_accepted: true\n    accepted_wait_s: 5\n    priority: 1"
    simulation.edit("deployments.yaml", old, old.replace("true", "false"))
    simulation.delete_record("docs-large")
    simulation.tgs("remove", "docs-large")
    simulation.copy_files()


@pytest.fixture(autouse=True)
def four_copies(simulation, quiet_start):
    """And requests reach them: Traefik takes 2 s to load the first route of a deployment."""
    simulation.wait("four copies serve", lambda: simulation.balanced(4) and simulation.ask(NAME) == 200, minutes=15)


def kill(simulation, place: str) -> None:
    simulation.on(place.split(":")[0], "docker", "kill", container(place))


def test_a_crashed_copy_is_replaced(simulation):
    began, place = time.time(), simulation.running()[0]
    kill(simulation, place)
    simulation.wait("it has left the route", lambda: len(simulation.routed()) == 3)
    simulation.wait("four copies serve again", lambda: simulation.balanced(4))
    errors = {status: n for status, n in simulation.answers(NAME, began).items() if status != 200}
    print(f"\n    errors: {errors}", end="")
    assert set(errors) <= {"cut"} and sum(errors.values()) <= 4  # answers that had begun on the copy


def test_a_copy_whose_engine_freezes_loses_no_waiting_request(simulation):
    """tgs-gpu finds it, the router asks another copy, and tgs-gpu starts the server again: the copy stays."""
    before = simulation.running()
    fault = STATE / before[0].split(":")[0] / f"{NAME}.frozen"
    began = time.time()
    fault.touch()
    time.sleep(20)
    fault.unlink()
    time.sleep(40)
    answers = simulation.answers(NAME, began)
    print(f"\n    answers: {dict(answers)}, longest wait {simulation.longest_wait(NAME, began):.1f} s", end="")
    assert set(answers) <= {200, "cut"} and answers["cut"] <= 4 and simulation.longest_wait(NAME, began) < 10
    assert simulation.running() == before
    simulation.wait("all copies serve", lambda: simulation.only_good_answers(NAME, time.time() - 10))


def test_a_copy_that_hangs_is_replaced(simulation):
    began, place = time.time(), simulation.running()[0]
    simulation.on(place.split(":")[0], "docker", "pause", container(place))
    simulation.wait(
        "Traefik sends nothing to it",
        lambda: "DOWN" in simulation.on("router-1", "curl", "-s", "localhost:8080/api/rawdata"),
    )
    settled = time.time()
    simulation.wait(
        "four copies serve again", lambda: simulation.balanced(4) and "paused" not in states(simulation), minutes=9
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
        "each GPU of the machine that is left has a copy",
        lambda: len(simulation.running()) == 3 and serving_on_a(simulation),
        8,
    )
    settled = time.time()
    simulation.compose("start", "gpu-b")
    simulation.wait("four copies serve on both machines", lambda: simulation.balanced(4), minutes=12)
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
    time.sleep(30)  # rounds of the scaler with one Traefik
    simulation.edit("deployments.yaml", "copies: auto", "copies: 3")  # the route still changes
    simulation.wait("a copy leaves the route", lambda: len(simulation.routed()) == 3)
    print(f"\n    during the change: {dict(simulation.answers(NAME, began) - simulation.answers(NAME, moved))}", end="")
    all_whole = simulation.long_answers(NAME, seconds=40)
    simulation.compose("start", f"traefik-{first}")  # it comes back while requests are in progress
    simulation.wait("both routes are the same", lambda: simulation.routed(router="router-1") == simulation.routed())
    assert all_whole() and simulation.only_good_answers(NAME, moved)
    simulation.edit("deployments.yaml", "copies: 3", "copies: auto")


def test_a_restarted_scaler_goes_on_from_what_runs(simulation):
    kill(simulation, simulation.running()[0])
    simulation.wait("a new copy starts", lambda: len(simulation.running()) > len(simulation.routed()))
    simulation.compose("kill", "scaler")
    simulation.compose("start", "scaler")
    simulation.wait("four copies serve", lambda: simulation.balanced(4))
    time.sleep(65)
    assert len(simulation.running()) == 4  # none twice


def test_a_broken_gpu_and_one_that_someone_else_uses_are_left_out(simulation):
    places = [(machine, gpu) for machine in ("gpu-a", "gpu-b") for gpu in range(3)]
    before = simulation.running()
    free = [(machine, gpu) for machine, gpu in places if f"{machine}:{9000 + 10 * gpu}" not in before]
    faults = [STATE / free[0][0] / f"broken-{free[0][1]}", STATE / free[-1][0] / f"used-{free[-1][1]}"]
    for fault in faults:
        fault.touch()
    began = time.time()
    for place in (before[0], before[-1]):  # each copy finds only its own GPU again
        kill(simulation, place)
    simulation.wait("the same four serve", lambda: simulation.balanced(4), minutes=15)
    assert simulation.running() == before
    assert set(simulation.answers(NAME, began)) <= {200, "cut"}
    for fault in faults:
        fault.unlink()
