"""`tgs apply` with pretend machines, copies and Traefik."""

from dataclasses import replace

import pytest
from world import World

from tgs.apply import NotApplied, apply
from tgs.fleet import Observer


@pytest.fixture
def run(company, deployments):
    def run(tier, before=lambda world: None, confirm=True, name="chat-small"):
        """Give `chat-small` another tier, apply it, and return the world and what was said."""
        records = deployments | {"chat-small": replace(deployments["chat-small"], tier=tier)}
        world, said = World(company, records), []
        world.in_progress = 0
        before(world)
        world.said = said
        observer = Observer(world.ask, world.get)
        apply(company, records, name, observer, lambda question: confirm, said.append, lambda seconds: None)
        return world

    return run


def test_a_sleeping_deployment_gets_a_copy_of_its_own(run):
    world = run("dedicated")
    [start, *routes] = world.requests
    assert start == ("gpu-d.internal", "start chat-small 4")  # the fuller machine
    assert {address for address, _ in routes} == {"router-1.internal", "router-2.internal"}
    assert {request for _, request in routes} == {"route chat-small 32 http://gpu-d.internal:9040"}
    assert "tier dedicated" in world.said[0] and world.said[-1] == "chat-small: done"


def test_a_copy_goes_when_the_deployment_sleeps_again(run):
    def before(world):
        world.route_to(world.add("gpu-c.internal", ("4",), "chat-small"), deployment="chat-small", limit=32)

    world = run("sleep_group", before)
    assert world.requests[-1] == ("gpu-c.internal", "stop chat-small 4")  # after both routers let it go
    assert [request.strip() for _, request in world.requests[:-1]] == ["route chat-small 32"] * 2


@pytest.mark.parametrize("has_a_gpu", [True, False])
def test_it_is_not_done_while_no_sleeping_copy_can_answer(run, has_a_gpu):
    worlds = []

    def before(world):
        if has_a_gpu:
            world.route_to(world.add("gpu-c.internal", ("4",), "chat-small"), deployment="chat-small", limit=32)
        world.up.clear()
        worlds.append(world)

    with pytest.raises(NotApplied, match="no sleeping copy of chat-small can answer yet"):
        run("sleep_group", before)
    assert not any("stop" in request for _, request in worlds[0].requests)


def test_it_is_not_done_when_a_router_is_lost_before_the_old_copy_stops(run):
    def before(world):
        world.route_to(world.add("gpu-c.internal", ("4",), "chat-small"), deployment="chat-small", limit=32)
        ask = world.ask

        def ask_and_lose_a_router(user, address, request):
            answer = ask(user, address, request)
            if len(world.requests) == 2:  # both routes are written
                world.silent.add("router-2.internal")
            return answer

        world.ask = ask_and_lose_a_router

    with pytest.raises(NotApplied, match="a router does not answer, so the old copies stay"):
        run("sleep_group", before)


def _full(world):
    world.busy = {"gpu-c.internal": ["4", "5"], "gpu-d.internal": ["4"]}


def _old_files(world):
    world.settings["gpu-c.internal"]["devices"] = {"4": 9040}


@pytest.mark.parametrize(
    "options, message",
    [
        ({"confirm": False}, "nothing changed"),
        ({"before": _full}, "no room for 1 more x A100-80GB. Nothing changed"),
        ({"before": _old_files}, "nothing changed. gpu-c.internal.*not up to date: devices"),
        ({"before": lambda world: world.silent.update(world.routes)}, "nothing changed"),
        ({"name": "docs-search"}, "no `copies` in its record"),
    ],
)
def test_when_it_cannot_reach_its_goal_it_changes_nothing(run, company, options, message):
    seen = []
    before = options.pop("before", lambda world: None)
    with pytest.raises(NotApplied, match=message):
        run("dedicated", lambda world: (before(world), seen.append(world)), **options)
    assert seen[0].requests == []


def test_a_new_copy_that_does_not_start_is_removed_and_reported(run):
    worlds = []

    def before(world):
        worlds.append(world)
        add = world.add
        world.add = lambda *args, **options: add(*args, **options | {"state": "exited"})

    with pytest.raises(NotApplied, match="new copy on gpu-d did not get ready(.|\n)*its last words"):
        run("dedicated", before)
    assert [request for _, request in worlds[0].requests] == ["start chat-small 4", "stop chat-small 4"]
