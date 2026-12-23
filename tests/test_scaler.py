import math
import random
from dataclasses import replace

import pytest

from tiered_gpu_serving import rules
from tiered_gpu_serving.scaler.decide import Load, Route, SetRoute, Start, Stop, decide
from tiered_gpu_serving.scaler.replay import SimulatedFleet, render, replay
from tiered_gpu_serving.settings import Capacity

QUIET = Load(0.1, 0.1)


@pytest.fixture
def listed(company, deployments):
    """Two H100 machines of 4 GPUs. `large` accepts no outage; `batch` and `chat` do."""
    large = replace(deployments["chat-large"], name="large", planned_floors=())
    chat = replace(large, name="chat", outage_accepted=True, priority=2)
    records = {d.name: d for d in (large, chat, replace(chat, name="batch", priority=3))}

    def make(*names, **scaler):
        rule = replace(company.scaler, deployments=names, mode="act", **scaler)
        return SimulatedFleet(replace(company, scaler=rule), records)

    return make


def settle(fleet, floors, loads=None, minutes=12):
    return [fleet.step(floors, loads or {}) for _ in range(minutes)][-1]


def machines_of(fleet, name):
    return sorted(copy.machine for copy, _ in fleet.copies.values() if copy.deployment == name)


def test_a_copy_is_added_at_70_percent_and_listed_only_once_it_is_ready(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    assert machines_of(fleet, "large") == ["gpu-a", "gpu-b"]
    assert fleet.step({"large": 2}, {"large": Load(1.39, 1.39)}).actions == []

    plan = fleet.step({"large": 2}, {"large": Load(1.41, 1.41)})
    assert [type(a) for a in plan.actions] == [Start]
    for _ in range(2):  # it starts for 3 minutes
        assert fleet.step({"large": 2}, {"large": Load(1.41, 1.41)}).actions == []
        assert len(fleet.routes["large"].urls) == 2
    fleet.step({"large": 2}, {"large": Load(1.41, 1.41)})
    assert len(fleet.routes["large"].urls) == 3
    assert fleet.routes["large"].limit == 3 * 24  # copies x concurrent requests of one copy


def test_load_that_wobbles_around_the_limit_starts_one_copy_and_keeps_it(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    starts = 0
    for minute in range(120):
        load = Load(1.45 if minute % 5 == 0 else 1.35, 1.45)
        starts += sum(isinstance(a, Start) for a in fleet.step({"large": 2}, {"large": load}).actions)
    assert starts == 1 and fleet.serving("large") == 3


def test_a_copy_leaves_the_list_first_and_stops_only_when_empty_and_gone_from_every_traefik(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2}, {"large": Load(2.0, 2.0)})
    assert fleet.serving("large") == 3
    old = dict(fleet.routes)

    plan = fleet.step({"large": 2}, {"large": Load(0.8, 0.89)})
    [change] = plan.actions
    assert isinstance(change, SetRoute) and len(change.urls) == 2
    left = {copy.machine for copy, _ in fleet.copies.values() if copy.url in change.urls}
    assert left == {"gpu-a", "gpu-b"}  # no outage accepted: never on one machine

    def plan_when(routes, requests):
        seen = fleet.see()
        copies = tuple(replace(c, in_progress=requests) for c in seen.copies)
        seen = replace(seen, copies=copies, routes=routes)
        return decide(fleet.company, fleet.deployments, {"large": 2}, {"large": Load(0.8, 0.89)}, seen).actions

    assert not any(isinstance(a, Stop) for a in plan_when((fleet.routes, old), 0))
    assert not any(isinstance(a, Stop) for a in plan_when((fleet.routes, None), 0))
    assert plan_when((fleet.routes, fleet.routes), 1) == []
    assert [type(a) for a in plan_when((fleet.routes, fleet.routes), 0)] == [Stop]


def test_without_metrics_no_copy_stops(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2}, {"large": Load(2.0, 2.0)})
    settle(fleet, {"large": 2}, {}, minutes=60)
    assert fleet.serving("large") == 3


def test_scaling_never_uses_the_headroom_and_the_shortage_is_reported(listed):
    fleet = listed("large", "chat")
    floors = {"large": 2, "chat": 1}
    plan = settle(fleet, floors, {"large": QUIET, "chat": Load(20.0, 20.0)}, minutes=30)
    # 8 GPUs: each machine keeps one free for the copy of `large` that the other one would lose.
    free = {name: len(gpus) for name, gpus in fleet.see().free_gpus.items()}
    assert free == {"gpu-a": 1, "gpu-b": 1}
    assert fleet.serving("chat") == 4 and plan.no_room["chat"] > 0

    fleet.fail("gpu-a")
    settle(fleet, floors, {"large": QUIET, "chat": Load(20.0, 20.0)})
    assert fleet.serving("large") == 2


def test_after_a_machine_failure_covered_floors_restart_first_then_by_priority(listed):
    fleet = listed("batch", "chat", "large")
    floors = {"batch": 2, "chat": 2, "large": 2}
    settle(fleet, floors)
    fleet.fail("gpu-b")
    order = []
    for _ in range(4):
        order += [a.deployment for a in fleet.step(floors, {}).actions if isinstance(a, Start)]
    assert order == ["large"]  # gpu-a has one GPU left; `large` accepts no outage
    fleet.down.clear()
    settle(fleet, floors)
    assert all(fleet.serving(name) >= floor for name, floor in floors.items())


def test_a_floor_outside_the_headroom_waits_instead_of_using_it(listed):
    fleet = listed("large", "chat")
    settle(fleet, {"large": 2, "chat": 7})
    assert (fleet.serving("large"), fleet.serving("chat")) == (2, 4)
    assert all(len(gpus) == 1 for gpus in fleet.see().free_gpus.values())


def test_no_outage_copies_that_share_a_machine_spread_out_again(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    fleet.fail("gpu-b")
    settle(fleet, {"large": 2})
    assert machines_of(fleet, "large") == ["gpu-a", "gpu-a"]
    fleet.down.clear()
    settle(fleet, {"large": 2}, {"large": QUIET})
    assert machines_of(fleet, "large") == ["gpu-a", "gpu-b"]


def test_free_gpus_go_by_priority_then_to_the_deployment_with_fewer_extra_copies(listed):
    fleet = listed("batch", "chat", actions_per_minute=2)
    floors = {"batch": 1, "chat": 1}
    settle(fleet, floors)
    plan = fleet.step(floors, {"batch": Load(9.0, 9.0), "chat": Load(1.3, 1.3)})
    assert [a.deployment for a in plan.actions if isinstance(a, Start)] == ["chat", "batch"]


def test_copies_started_by_hand_keep_serving_until_the_scalers_own_copies_do(listed):
    fleet = listed("large")
    by_hand = frozenset({"http://gpu-a.internal:8000"})
    fleet.routes["large"] = Route(by_hand, None)
    seen = []
    for _ in range(8):
        fleet.step({"large": 2}, {"large": QUIET})
        seen.append(by_hand <= fleet.routes["large"].urls)
        assert fleet.serving("large") > 0 or seen[-1]
    assert seen[0] and not seen[-1] and fleet.serving("large") == 2


def test_copies_on_a_machine_that_missed_a_check_still_count(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    seen = fleet.see()
    here = tuple(c for c in seen.copies if c.machine != "gpu-b")
    free = {"gpu-a": seen.free_gpus["gpu-a"]}
    unsure = replace(seen, copies=here, free_gpus=free, unsure=frozenset({"gpu-b"}))
    arguments = (fleet.company, fleet.deployments, {"large": 2}, {"large": QUIET})
    assert decide(*arguments, unsure).actions == []
    failed = decide(*arguments, replace(unsure, unsure=frozenset())).actions
    # Its entry stays in the list: Traefik's health check skips it. The limit counts the copies that serve.
    assert [type(a) for a in failed] == [SetRoute, Start]
    assert set(failed[0].urls) == fleet.routes["large"].urls and failed[0].limit == 24


@pytest.mark.parametrize("seed", range(5))
def test_under_random_traffic_and_failures_the_limits_always_hold(listed, seed):
    dice = random.Random(seed)
    fleet = listed("large", "chat", "batch")
    floors = {"large": 2, "chat": 1, "batch": 1}
    demand = dict.fromkeys(floors, 0.5)
    windows = {name: [] for name in floors}
    settle(fleet, floors)
    for minute in range(600):
        if minute in (200, 400):
            fleet.down.clear()
        elif minute in (150, 350):
            fleet.fail(dice.choice(["gpu-a", "gpu-b"]))
        for name in floors:
            demand[name] = min(7.0, max(0.0, demand[name] + dice.uniform(-0.4, 0.4)))
            windows[name] = [*windows[name], demand[name]][-31:]
        before = {name: fleet.serving(name) for name in floors}
        plan = fleet.step(floors, {n: Load(w[-1], max(w)) for n, w in windows.items()})
        copies = [copy for copy, _ in fleet.copies.values()]
        gpus = [(copy.machine, gpu) for copy in copies for gpu in copy.gpus]
        assert len(gpus) == len(set(gpus))
        assert len({copy.url for copy in copies}) == len(copies)
        assert sum(not isinstance(a, SetRoute) for a in plan.actions) <= 4
        for name, floor in floors.items():
            assert fleet.held(name) <= rules.ceiling(fleet.deployments[name], floor) + 1  # one may be draining
            if not fleet.down:
                assert fleet.serving(name) >= min(before[name], floor)


def test_replay_shows_what_a_daily_rhythm_would_free(listed):
    fleet = listed("chat")
    day = [1.3 - 1.2 * math.cos(2 * math.pi * minute / 1440) for minute in range(1440)]  # 0.1 to 2.5 copies' worth
    one_copy = Capacity(rps=6, concurrent=24)
    deployments = {"chat": replace(fleet.deployments["chat"], capacity=one_copy, placed_on=("gpu-a",) * 4)}
    past = {"chat": rules.Traffic([v * 6 for v in day], [math.nan] * 1440)}
    result = replay(fleet.company, deployments, past)["chat"]
    assert (result.floor.copies, result.highest, result.over_capacity, result.no_room) == (1, 4, 0, 0)
    assert 2 < result.held_minutes / 1440 < 3.5
    assert "GPUs fewer than today" in render(fleet.company, deployments, past, {"chat": result})
