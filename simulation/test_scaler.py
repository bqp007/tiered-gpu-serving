"""The scaler from the first day on: scenarios in order, in the running simulation, at the scaler's real pace.
See simulation/README.md. One copy of chat-large or of docs-large serves 4 requests per second, 8 at once."""

import time

import pytest
from conftest import STATE, container

NAME = "chat-large"
OTHER = "docs-large"
pytestmark = pytest.mark.usefixtures("first_settings", "quiet_start")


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
    simulation.wait("the four planned copies serve", lambda: simulation.balanced(4))
    assert simulation.only_good_answers(NAME, acting)
    simulation.on("gpu-a", "docker", "rm", "-f", "by-hand")


def test_two_models_give_each_other_the_copies_that_their_traffic_does_not_need(simulation):
    def serve(chat: int, docs: int) -> bool:
        return all(
            simulation.running(name) == simulation.routed(name) and len(simulation.routed(name)) == copies
            for name, copies in ((NAME, chat), (OTHER, docs))
        )

    simulation.wait("every GPU has a planned copy", lambda: serve(chat=4, docs=2))
    began = time.time()
    all_whole = simulation.long_answers(NAME, seconds=150)
    simulation.traffic(docs_large=10)  # 10 / 4 = 2.5 copies' worth, at 70% load: 4 copies
    simulation.wait("a copy of chat-large leaves the route", lambda: len(simulation.routed()) == 3)
    assert len(simulation.running()) == 4  # it still works on its long answers
    assert all_whole()
    simulation.wait("docs-large has the four copies that it needs", lambda: serve(chat=2, docs=4))
    assert simulation.only_good_answers(NAME, began)

    simulation.traffic(docs_large=0.5, chat_large=10)
    simulation.wait("chat-large has them", lambda: serve(chat=4, docs=2), minutes=8)
    simulation.traffic(docs_large=0)
    for name in (NAME, OTHER):
        print(f"\n    {name}: {dict(simulation.answers(name, began))}", end="")
        assert set(simulation.answers(name, began)) <= {200, 429}  # until the copies serve, some are too many at once


def test_far_more_requests_than_the_planned_copies_can_serve_get_429_and_wait_for_nothing(simulation):
    simulation.wait("four copies serve", lambda: simulation.balanced(4))
    began = time.time()
    simulation.traffic(chat_large=40)  # they serve 16
    time.sleep(30)
    simulation.traffic(chat_large=0.5)
    time.sleep(15)
    answers = simulation.answers(NAME, began)
    print(f"\n    answers: {dict(answers)}, longest wait {simulation.longest_wait(NAME, began):.1f} s", end="")
    assert (
        answers.keys() == {200, 429} and simulation.longest_wait(NAME, began) < 12
    )  # 5 s accepted, a look each second, and the router's two more attempts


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
    simulation.wait("four copies serve", lambda: simulation.balanced(4))


def test_a_new_version_replaces_the_copies_without_an_error(simulation):
    began, old = time.time(), versions(simulation)
    simulation.edit("deployments.yaml", "Qwen/Qwen3-32B", "Qwen/Qwen3-32B-v2")
    simulation.wait(
        "all four copies are new", lambda: simulation.balanced(4) and not {*versions(simulation)} & {*old}, minutes=10
    )
    assert simulation.only_good_answers(NAME, began)


def versions(simulation) -> list[str]:
    """Of each copy."""
    command = ["docker", "ps", "--filter", f"label=tgs.deployment={NAME}", "--format", '{{.Label "tgs.version"}}']
    return [version for machine in ("gpu-a", "gpu-b") for version in simulation.on(machine, *command).split()]


def test_a_new_version_that_does_not_start_takes_the_gpu_of_one_spare_copy_at_most(simulation):
    began = time.time()
    simulation.edit("deployments.yaml", "Qwen/Qwen3-32B-v2", "Qwen/Qwen3-32B-broken")
    simulation.wait(
        "a copy with it has failed", lambda: "failed its checks" in str(simulation.scaler_log(began)), minutes=7
    )
    time.sleep(60)
    assert len(simulation.routed()) >= 3 and simulation.only_good_answers(NAME, began)
    simulation.edit("deployments.yaml", "Qwen/Qwen3-32B-broken", "Qwen/Qwen3-32B-v2")
    simulation.wait("the good version runs on four copies", lambda: simulation.balanced(4), minutes=8)
    assert simulation.only_good_answers(NAME, began)
