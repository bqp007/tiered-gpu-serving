"""One deployment through all tiers under traffic, in the running lab. See lab/README.md."""

import time

import pytest

NAME = "chat-small"
ACCEPTED_WAIT_S = 5


@pytest.fixture(autouse=True)
def quiet_end(lab):
    yield
    lab.traffic(chat_small=0)


def switch(lab, old: str, new: str) -> None:
    line = "copies: 1  # of its own, in the other two tiers\n    tier: "
    lab.edit("deployments.yaml", line + old, line + new)
    began = time.time()
    said = lab.apply(NAME)
    print(f"\n    {time.time() - began:4.0f} s for `tgs apply`, {said.count('route: ')} route changes", end="")
    assert said.rstrip().endswith("done"), said


def test_a_deployment_moves_through_all_tiers_and_no_request_fails(lab):
    lab.wait("it answers from its sleep group", lambda: lab.burst(NAME, 4, hold_s=0) == {200: 4})
    lab.traffic(chat_small=2)
    began = time.time()
    time.sleep(10)
    switch(lab, "sleep_group", "dedicated")
    [place] = lab.routed(NAME)
    assert place in ("gpu-c:9010", "gpu-d:9010") and lab.running(NAME) == [place]

    # Above its limit of 32 requests at once, its sleeping copies help.
    seen = lab.burst(NAME, 60, hold_s=1)
    assert seen == {200: 60}

    switch(lab, "dedicated", "warm_slice")
    [place] = lab.routed(NAME)
    assert place.split(":")[1] in ("9020", "9021") and lab.running(NAME) == [place]

    switch(lab, "warm_slice", "sleep_group")
    assert lab.routed(NAME) == lab.running(NAME) == []
    time.sleep(10)
    assert lab.only_good_answers(NAME, began)
    waits = [r["first_s"] for r in lab.requests(NAME, began)]
    print(f"\n    {len(waits)} requests, longest wait {max(waits):.1f} s", end="")
    assert max(waits) < ACCEPTED_WAIT_S


def test_a_model_that_is_too_busy_to_share_borrows_a_gpu_and_gives_it_back(lab):
    lab.edit("deployments.yaml", "copies: 1  #", "copies: auto  #")
    began = time.time()
    lab.traffic(chat_small=8)  # requests are in progress all the time
    lab.wait("it has a GPU of its own", lambda: len(lab.routed(NAME)) == 1, minutes=6)
    lab.traffic(chat_small=0.1)
    lab.wait("it only sleeps again", lambda: not lab.routed(NAME) and not lab.copies(NAME), minutes=8)
    assert lab.only_good_answers(NAME, began)
    lab.edit("deployments.yaml", "copies: auto  #", "copies: 1  #")
