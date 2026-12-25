"""What the observer makes of the answers of machines, copies and Traefik, over some minutes."""

from datetime import UTC, datetime, timedelta

import pytest
from world import World

from tgs.connections.observer import Observer

NOW = datetime(2027, 1, 4, 12, tzinfo=UTC)


@pytest.fixture
def world(company, deployments):
    return World(company, deployments, NOW)


def test_it_reads_copies_requests_and_free_devices(world, company, deployments):
    ready = world.add("gpu-a.internal", ("0", "1"))
    new = world.add("gpu-b.internal", age_minutes=2)
    world.add("gpu-b.internal", ("3",), state="stopped")
    world.route_to(ready)
    world.silent.add(new)
    world.add("gpu-c.internal", ("6:1",), "chat-small")
    world.busy = {"gpu-b.internal": ["2"], "gpu-d.internal": ["4"]}
    fleet = Observer(world.ask, world.get).fleet(company, deployments, NOW)
    seen = [(c.devices[0], c.state, c.in_progress) for c in fleet.copies]
    assert seen == [("0", "ready", 3), ("0", "starting", None), ("3", "failed", 3), ("6:1", "ready", 3)]
    assert fleet.free == {
        ("gpu-a", "H100-80GB"): ("2", "3"),
        ("gpu-b", "H100-80GB"): ("1",),
        ("gpu-c", "A100-80GB"): ("4", "5"),
        ("gpu-c", "A100-80GB 1g.10gb"): ("6:0",),
        ("gpu-c", "A100-80GB 2g.20gb"): (),
        ("gpu-c", "A100-80GB 3g.40gb"): ("6:2",),
        ("gpu-d", "A100-80GB"): (),
    }
    assert fleet.doubtful == {("gpu-b", "3")}
    assert fleet.routes[0]["chat-large"].urls == {ready} and fleet.routes[0]["chat-large"].limit == 24
    assert fleet.sleeping == {"search-rerank", "chat-small"}


def test_a_copy_and_a_machine_fail_only_after_three_minutes_without_an_answer(world, company, deployments):
    silent, other = world.add("gpu-a.internal"), world.add("gpu-a.internal", ("1",))
    world.route_to(silent, other)
    world.silent |= {silent, "gpu-b.internal"}
    world.up |= {other}
    observer = Observer(world.ask, world.get)
    seen = [observer.fleet(company, deployments, NOW + timedelta(minutes=m)) for m in (0, 2, 3)]
    assert other in seen[-1].reached and silent not in seen[-1].reached
    assert [fleet.copies[0].state for fleet in seen] == ["silent", "silent", "failed"]
    assert [bool(fleet.unsure) for fleet in seen] == [True, True, False]
    assert seen[-1].failed == {"gpu-b"}


@pytest.mark.parametrize(
    "age_minutes, routed, silent_minutes, state",
    [
        (2, False, 4, "starting"),  # it still starts
        (20, False, 4, "failed"),  # it never got ready
        (2, True, 4, "failed"),  # it was ready before: no patience
        (60, True, 2, "silent"),
    ],
)
def test_how_long_a_silent_copy_is_waited_for(world, company, deployments, age_minutes, routed, silent_minutes, state):
    url = world.add("gpu-a.internal", age_minutes=age_minutes)
    world.route_to(*([url] if routed else []))
    observer = Observer(world.ask, world.get)
    # One good answer in between: the time starts again.
    for minute, silence in [(-9, {url}), (-1, set()), (0, {url}), (silent_minutes, {url})]:
        world.silent = silence
        fleet = observer.fleet(company, deployments, NOW + timedelta(minutes=minute))
    assert fleet.copies[0].state == state


def test_a_new_copy_that_never_serves_its_own_model_fails_and_frees_its_device(world, company, deployments):
    url = world.add("gpu-a.internal", age_minutes=20)
    world.routes["router-1.internal"]["chat-small"] = ([url], 24)  # its route still names the reused port
    world.answers_as = "another-model"
    observer = Observer(world.ask, world.get)
    observer.fleet(company, deployments, NOW)
    later = observer.fleet(company, deployments, NOW + timedelta(minutes=3))
    assert later.copies[0].state == "failed" and later.doubtful == {("gpu-a", "0")}
    world.copies["gpu-a.internal"].clear()
    assert observer.fleet(company, deployments, NOW + timedelta(minutes=62)).doubtful == {("gpu-a", "0")}
    assert observer.fleet(company, deployments, NOW + timedelta(minutes=63)).doubtful == set()


def test_a_copy_whose_server_starts_again_has_the_time_of_a_start(world, company, deployments):
    url = world.add("gpu-a.internal")
    world.route_to(url)
    world.loading.add(url)
    observer = Observer(world.ask, world.get)
    states = [observer.fleet(company, deployments, NOW + timedelta(minutes=m)).copies[0].state for m in (0, 14, 15)]
    assert states == ["starting", "starting", "failed"]


def test_a_copy_that_only_traefik_reaches_is_not_failed(world, company, deployments):
    url = world.add("gpu-a.internal")
    world.route_to(url)
    world.silent, world.up = {url}, {url}
    observer = Observer(world.ask, world.get)
    states = [observer.fleet(company, deployments, NOW + timedelta(minutes=m)).copies[0].state for m in range(5)]
    assert states == ["ready"] * 5
