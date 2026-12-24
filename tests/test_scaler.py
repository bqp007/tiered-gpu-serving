import math
import random
from dataclasses import replace

import pytest

from tiered_gpu_serving import rules
from tiered_gpu_serving.scaler.decide import Load, Route, SetRoute, Start, Stop, decide
from tiered_gpu_serving.scaler.replay import SimulatedFleet, render, replay
from tiered_gpu_serving.settings import Capacity, Scaler

QUIET = Load(0.1, 0.1)


@pytest.fixture
def listed(company, deployments):
    """Two H100 machines of 4 GPUs. `large` accepts no outage; `batch` and `chat` do."""
    facts = {"capacity": Capacity(6, 24), "copy_start_s": 180, "forecast_peak_rps": 40}  # so the ceiling is 7
    large = replace(deployments["chat-large"], name="large", planned_floors=(), **facts)
    chat = replace(large, name="chat", outage_accepted=True, priority=2)
    records = {d.name: d for d in (large, chat, replace(chat, name="batch", priority=3))}

    def make(*names, **scaler):
        rule = Scaler(deployments=names, mode="act", **scaler)
        return SimulatedFleet(replace(company, scaler=rule), {name: records[name] for name in names})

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
        load = Load(1.45 if minute % 5 == 0 else 0.8, 1.45)  # low now, but not for 30 minutes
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
    assert left == {"gpu-a", "gpu-b"}
    # Of the two copies on gpu-a, the one with fewer requests leaves.
    before = replace(fleet.see(), routes=(old,))
    uneven = replace(before, copies=tuple(replace(c, in_progress=5 - c.gpus[0]) for c in before.copies))
    [route] = decide(fleet.company, fleet.deployments, {"large": 2}, {"large": Load(0.8, 0.89)}, uneven).actions
    assert all(url.endswith(":9000") for url in route.urls)
    # Also when the emptiest copy is the only one on its machine: no outage accepted.
    lone = replace(before, copies=tuple(replace(c, in_progress=c.machine == "gpu-a") for c in before.copies))
    [route] = decide(fleet.company, fleet.deployments, {"large": 2}, {"large": Load(0.8, 0.89)}, lone).actions
    assert len(route.urls) == 2 and any("gpu-b" in url for url in route.urls)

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


def test_a_copy_above_the_floor_is_itself_a_reserve_for_the_floor(listed):
    fleet = listed("large")
    small = {name: replace(fleet.company.machines[name], scaler_gpus=(0, 1)) for name in ("gpu-a", "gpu-b")}
    fleet.company = replace(fleet.company, machines=fleet.company.machines | small)
    settle(fleet, {"large": 2}, {"large": Load(2.5, 2.5)}, minutes=20)
    assert machines_of(fleet, "large") == ["gpu-a", "gpu-a", "gpu-b", "gpu-b"]  # two are left if a machine fails


def test_after_a_machine_failure_covered_floors_restart_first(listed):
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


def test_when_a_machine_returns_its_copy_is_used_and_the_replacement_beside_the_other_copy_is_stopped(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    [(place, (lost, _))] = [item for item in fleet.copies.items() if item[0][0] == "gpu-b"]
    fleet.fail("gpu-b")
    [_, start] = fleet.step({"large": 2}, {"large": QUIET}).actions
    assert start.machine == "gpu-a"
    fleet.down.clear()
    fleet.copies[place] = (lost, fleet.minute + 2)  # ready in the same minute as its replacement
    actions = [a for _ in range(10) for a in fleet.step({"large": 2}, {"large": QUIET}).actions]
    assert [(type(a), a.machine) for a in actions if not isinstance(a, SetRoute)] == [(Stop, "gpu-a")]
    assert machines_of(fleet, "large") == ["gpu-a", "gpu-b"]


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


def test_free_gpus_go_by_priority(listed):
    fleet = listed("batch", "chat", actions_per_minute=2)
    floors = {"batch": 1, "chat": 1}
    settle(fleet, floors)
    plan = fleet.step(floors, {"batch": Load(9.0, 9.0), "chat": Load(2.0, 2.0)})
    assert [a.deployment for a in plan.actions if isinstance(a, Start)] == ["chat", "chat"]


def test_copies_started_by_hand_keep_serving_until_enough_of_the_scalers_own_copies_do(listed):
    fleet = listed("large", actions_per_minute=1)
    by_hand = "http://gpu-a.internal:8000"
    fleet.routes["large"] = Route(frozenset({by_hand}), None)
    seen = set()
    for _ in range(12):
        fleet.step({"large": 2}, {"large": QUIET})
        seen.add((fleet.serving("large"), by_hand in fleet.routes["large"].urls))
    assert seen == {(0, True), (1, True), (2, False)}


@pytest.mark.parametrize(
    "name, copies, load, gpus_on_b",
    [
        ("chat", 1, QUIET, 4),
        ("large", 2, QUIET, 4),
        ("large", 3, Load(1.5, 1.5), 4),
        ("large", 4, Load(2.5, 2.5), 4),
        ("large", 2, QUIET, 1),  # its copy on gpu-b has no free GPU beside it
    ],
)
def test_a_new_version_replaces_every_copy_one_at_a_time(listed, name, copies, load, gpus_on_b):
    fleet = listed(name)
    small = replace(fleet.company.machines["gpu-b"], scaler_gpus=tuple(range(gpus_on_b)))
    fleet.company = replace(fleet.company, machines=fleet.company.machines | {"gpu-b": small})
    floors, loads = {name: min(copies, 2)}, {name: load}
    settle(fleet, floors, loads, minutes=20)
    machines = set(machines_of(fleet, name))
    assert fleet.serving(name) == copies and len(machines) == min(copies, 2)
    fleet.copies = {key: (replace(copy, current=False), at) for key, (copy, at) in fleet.copies.items()}
    for _ in range(60):
        fleet.step(floors, loads)
        assert fleet.serving(name) >= copies and fleet.held(name) <= copies + 1
        if gpus_on_b > 1:
            serving = {c.machine for c, _ in fleet.copies.values() if c.url in fleet.routes[name].urls}
            assert len(serving) == len(machines)
    assert all(copy.current for copy, _ in fleet.copies.values()) and len(set(machines_of(fleet, name))) == len(
        machines
    )
    assert fleet.step(floors, loads).actions == []


def test_an_update_borrows_the_gpus_that_are_kept_free_and_gives_them_back(listed):
    fleet = listed("large", "chat")
    floors, loads = {"large": 2, "chat": 1}, {"large": QUIET, "chat": Load(2.5, 2.5)}
    settle(fleet, floors, loads, minutes=30)
    assert (fleet.serving("large"), fleet.serving("chat")) == (2, 4)  # the two free GPUs are the headroom
    fleet.copies = {key: (replace(copy, current=False), at) for key, (copy, at) in fleet.copies.items()}
    for _ in range(60):
        fleet.step(floors, loads)
        assert fleet.serving("large") >= 2 and fleet.serving("chat") >= 4
    assert all(copy.current for copy, _ in fleet.copies.values())
    assert [len(gpus) for gpus in fleet.see().free_gpus.values()] == [1, 1]

    loads["chat"] = Load(20.0, 20.0)  # more than the GPUs can serve: the new version waits, the headroom stays
    fleet.copies = {key: (replace(copy, current=False), at) for key, (copy, at) in fleet.copies.items()}
    plan = settle(fleet, floors, loads, minutes=60)
    assert [len(gpus) for gpus in fleet.see().free_gpus.values()] == [1, 1] and plan.no_room["chat"]


def test_a_new_version_that_never_gets_ready_leaves_the_old_copies_serving(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    routes = fleet.routes["large"]
    fleet.copies = {key: (replace(copy, current=False), at) for key, (copy, at) in fleet.copies.items()}
    for _ in range(30):
        plan = decide(fleet.company, fleet.deployments, {"large": 2}, {"large": QUIET}, fleet.see())
        for action in plan.actions:
            if isinstance(action, Start):
                fleet.copies = {k: v for k, v in fleet.copies.items() if not v[0].current}  # it crashes at once
            else:
                fleet.do(action)
    assert fleet.routes["large"] == routes and fleet.held("large") == 2


def test_the_port_of_a_lost_copy_never_gets_its_clients_requests_again(listed):
    fleet = listed("chat")
    settle(fleet, {"chat": 1})
    [copy] = [copy for copy, _ in fleet.copies.values()]
    broken = replace(fleet.see(), copies=(replace(copy, state="failed"),), free_gpus={})
    actions = decide(fleet.company, fleet.deployments, {"chat": 1}, {}, broken).actions
    assert [(type(a), getattr(a, "urls", None)) for a in actions] == [(SetRoute, ()), (Stop, None)]


def test_a_gpu_where_a_copy_did_not_start_is_the_last_choice(listed):
    fleet = listed("chat")
    seen = replace(fleet.see(), doubtful_gpus=frozenset({("gpu-a", 0)}))
    [start] = decide(fleet.company, fleet.deployments, {"chat": 1}, {}, seen).actions
    assert (start.machine, start.gpus) == ("gpu-a", (1,))


def test_a_machine_that_missed_a_check_keeps_its_copies_and_a_failed_one_loses_them(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    seen = fleet.see()
    here = tuple(c for c in seen.copies if c.machine != "gpu-b")
    free = {"gpu-a": seen.free_gpus["gpu-a"]}
    unsure = replace(seen, copies=here, free_gpus=free, unsure=frozenset({"gpu-b"}))
    arguments = (fleet.company, fleet.deployments, {"large": 2}, {"large": QUIET})
    assert decide(*arguments, unsure).actions == []

    failed = replace(unsure, unsure=frozenset(), failed=frozenset({"gpu-b"}))
    [change, start] = decide(*arguments, failed).actions
    assert change.urls == (here[0].url,) and change.limit == 24 and start.machine == "gpu-a"
    # Only the scaler lost the machine: the copy there still serves its users, so it stays in the list.
    assert [type(a) for a in decide(*arguments, replace(failed, reached=fleet.routes["large"].urls)).actions] == [Start]


def test_a_hand_started_copy_on_a_machine_outside_the_pool_leaves_the_list_too(listed):
    fleet = listed("large")
    fleet.routes["large"] = Route(frozenset({"http://gpu-c.internal:8000"}), None)  # gpu-c has no scaler_gpus
    settle(fleet, {"large": 2}, {"large": QUIET})
    assert fleet.routes["large"].urls == {copy.url for copy, _ in fleet.copies.values()}


def test_a_copy_that_answers_without_its_metrics_still_holds_its_gpu(listed):
    fleet = listed("large")
    fleet.step({"large": 2}, {})
    seen = fleet.see()
    mute = tuple(replace(c, state="ready", in_progress=None) for c in seen.copies)
    assert len(mute) == 2
    plan = decide(fleet.company, fleet.deployments, {"large": 2}, {}, replace(seen, copies=mute))
    assert plan.actions == []  # neither listed nor started once more


def test_a_gap_in_the_metrics_blocks_a_removal_but_not_an_addition():
    gap = [math.nan]
    assert Load.of([0.9] + [0.2] * 30) == Load(0.2, 0.9)
    assert Load.of([0.2] * 10 + gap + [0.2] * 20).highest is None
    assert Load.of([0.2] * 10 + gap + [2.0] * 20).now == 2.0
    assert Load.of([0.2] * 28 + gap * 3).now is None


@pytest.mark.parametrize("seed", range(5))
def test_under_random_traffic_failures_and_versions_the_limits_hold_and_it_comes_to_rest(listed, seed):
    dice = random.Random(seed)
    fleet = listed("large", "chat", "batch", actions_per_minute=2)
    fleet.deployments = {n: replace(d, forecast_peak_rps=12) for n, d in fleet.deployments.items()}  # ceiling 2
    floors = {"large": 2, "chat": 1, "batch": 1}
    demand = dict.fromkeys(floors, 0.5)
    windows = {name: [] for name in floors}
    settle(fleet, floors)
    for minute in range(600):
        if minute in (200, 400):
            fleet.down.clear()
        elif minute in (150, 350):
            fleet.fail(dice.choice(["gpu-a", "gpu-b"]))
        elif minute in (100, 340, 500, 590):
            new = dice.choice(list(floors))
            fleet.copies = {
                key: (replace(copy, current=copy.current and copy.deployment != new), at)
                for key, (copy, at) in fleet.copies.items()
            }
        for name in floors:
            demand[name] = min(7.0, max(0.0, demand[name] + dice.uniform(-0.4, 0.4)))
            windows[name] = [*windows[name], demand[name]][-31:]
        before = {name: fleet.serving(name) for name in floors}
        plan = fleet.step(floors, {n: Load(w[-1], max(w)) for n, w in windows.items()})
        copies = [copy for copy, _ in fleet.copies.values()]
        gpus = [(copy.machine, gpu) for copy in copies for gpu in copy.gpus]
        assert len(gpus) == len(set(gpus))
        assert len({copy.url for copy in copies}) == len(copies)
        assert sum(not isinstance(a, SetRoute) for a in plan.actions) <= 2
        for name, floor in floors.items():
            assert fleet.held(name) <= rules.ceiling(fleet.deployments[name], floor) + 1  # one may be draining
            if not fleet.down:
                assert fleet.serving(name) >= min(before[name], floor)
    steady = {name: Load(demand[name], demand[name]) for name in floors}
    settle(fleet, floors, steady, minutes=110)
    for _ in range(25):
        plan = fleet.step(floors, steady)
        assert plan.actions == []
    assert all(copy.current or plan.no_room[copy.deployment] for copy, _ in fleet.copies.values())


def test_replay_shows_what_a_daily_rhythm_would_free(listed):
    fleet = listed("chat")
    day = [1.3 - 1.2 * math.cos(2 * math.pi * minute / 1440) for minute in range(1440)]  # 0.1 to 2.5 copies' worth
    one_copy = Capacity(rps=6, concurrent=24)
    deployments = {"chat": replace(fleet.deployments["chat"], capacity=one_copy, placed_on=("gpu-a",) * 4)}
    past = {"chat": rules.Traffic([v * 6 for v in day], [math.nan] * 1440)}
    result = replay(fleet.company, deployments, past)["chat"]
    assert (result.floor.copies, result.highest, result.over_capacity, result.no_room) == (1, 4, 0, 0)
    assert 2 < result.held_minutes / 1440 < 3.5
    short = {"chat": replace(deployments["chat"], forecast_peak_rps=6)}  # ceiling 1
    assert replay(fleet.company, short, past)["chat"].over_capacity == sum(v > 1 for v in day)
    assert "GPUs fewer than today" in render(fleet.company, deployments, past, {"chat": result})
