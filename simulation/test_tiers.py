"""One deployment through all tiers under traffic, in the running simulation. See simulation/README.md."""

import time

import pytest
from conftest import STATE

NAME = "chat-small"
ACCEPTED_WAIT_S = 5


@pytest.fixture(autouse=True)
def quiet_end(simulation):
    yield
    simulation.traffic(chat_small=0)


def switch(simulation, old: str, new: str) -> None:
    line = "copies: 1  # of its own, in the other two tiers\n    tier: "
    simulation.edit("deployments.yaml", line + old, line + new)
    began = time.time()
    said = simulation.tgs("apply", NAME)
    print(f"\n    {time.time() - began:4.0f} s for `tgs apply`, {said.count('route of ')} route changes", end="")
    assert said.rstrip().endswith("done"), said


def test_a_deployment_moves_through_all_tiers_and_no_request_fails(simulation):
    simulation.wait("it answers from its sleep group", lambda: simulation.burst(NAME, 4, hold_s=0) == {200: 4})
    simulation.traffic(chat_small=2)
    began = time.time()
    time.sleep(10)
    switch(simulation, "sleep_group", "dedicated")
    [place] = simulation.routed(NAME)
    assert place in ("gpu-c:9010", "gpu-d:9010") and simulation.running(NAME) == [place]

    switch(simulation, "dedicated", "warm_slice")
    [place] = simulation.routed(NAME)
    assert place.split(":")[1] in ("9020", "9021") and simulation.running(NAME) == [place]

    switch(simulation, "warm_slice", "sleep_group")
    assert simulation.routed(NAME) == simulation.running(NAME) == []
    time.sleep(10)
    assert simulation.only_good_answers(NAME, began)
    waits = [r["first_s"] for r in simulation.requests(NAME, began)]
    print(f"\n    {len(waits)} requests, longest wait {max(waits):.1f} s", end="")
    assert max(waits) < ACCEPTED_WAIT_S


def test_a_model_that_is_too_busy_to_share_borrows_a_gpu_and_gives_it_back(simulation):
    simulation.edit("deployments.yaml", "copies: 1  #", "copies: auto  #")
    began = time.time()
    simulation.traffic(chat_small=8)  # requests are in progress all the time
    simulation.wait("it has a GPU of its own", lambda: len(simulation.routed(NAME)) == 1, minutes=6)
    simulation.traffic(chat_small=0.1)
    simulation.wait(
        "it only sleeps again", lambda: not simulation.routed(NAME) and not simulation.copies(NAME), minutes=8
    )
    assert simulation.only_good_answers(NAME, began)
    simulation.edit("deployments.yaml", "copies: auto  #", "copies: 1  #")


def test_a_new_deployment_has_its_planned_copies_until_its_history_is_measured(simulation):
    simulation.edit("deployments.yaml", "copies: 1  #", "copies: auto  #")
    simulation.edit("company.yaml", "history_days: 0", "history_days: 1")
    simulation.wait("it is new, so its copy serves", lambda: len(simulation.routed(NAME)) == 1)
    time.sleep(240)
    assert len(simulation.routed(NAME)) == 1  # however little traffic there is
    simulation.edit("company.yaml", "history_days: 1", "history_days: 0")
    simulation.wait("it only sleeps", lambda: not simulation.routed(NAME) and not simulation.copies(NAME), minutes=8)
    simulation.edit("deployments.yaml", "copies: auto  #", "copies: 1  #")


def test_a_removed_deployment_leaves_nothing_behind(simulation):
    switch(simulation, "sleep_group", "dedicated")
    before = simulation.delete_record(NAME)
    assert simulation.tgs("remove", NAME).rstrip().endswith("this deletes its keys and its sleeping copies")
    assert simulation.copies(NAME) == {} and simulation.routed(NAME) == []
    simulation.copy_files()
    simulation.wait("its name leads nowhere", lambda: simulation.ask(NAME) == 404)
    (STATE / "settings/deployments.yaml").write_text(before)
    simulation.edit("deployments.yaml", "tier: dedicated\n    slice", "tier: sleep_group\n    slice")
