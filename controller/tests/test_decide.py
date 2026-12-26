from collections.abc import Collection
from dataclasses import replace

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from tgs.commands.replay import SimulatedFleet
from tgs.decisions.copies import Need, Past, need_of
from tgs.decisions.decide import decide, plan_for
from tgs.fleet import Route, SetRoute, Start, Stop
from tgs.settings import Scaler

H100, A100 = "H100-80GB", "A100-80GB"


def load(now, highest=None):
    """In copies' worth of work."""
    return {"demand": now, "highest": now if highest is None else highest}


QUIET = load(0.1)


class FaultyFleet(SimulatedFleet):
    """Its machines can fail. A test gives the floors and the loads, and the records set the ceilings. Only the tests of
    spare copies have them: the others see what the traffic needs."""

    keep_spares: Collection[str] = ()

    def __init__(self, *args):
        super().__init__(*args)
        self.down = set()

    def see(self):
        seen = super().see()
        free = {place: devices for place, devices in seen.free.items() if place[0] not in self.down}
        return replace(seen, free=free, failed=frozenset(self.down))

    def fail(self, machine):
        self.down.add(machine)
        self.copies = {key: value for key, value in self.copies.items() if key[0] != machine}

    def needs(self, floors, loads):
        needs = {name: need_of(self.company, self.deployments[name], Past(floor)) for name, floor in floors.items()}
        changes = {name: {"floor": floors[name], "keeps_spares": name in self.keep_spares} for name in floors}
        return {name: replace(need, **changes[name], **loads.get(name, {})) for name, need in needs.items()}

    def step(self, floors, loads):
        return super().step(self.needs(floors, loads))

    def plan(self, floors, loads, seen):
        return decide(self.company, self.deployments, self.needs(floors, loads), seen)

    def free(self):
        return {machine: len(devices) for (machine, kind), devices in self.see().free.items() if kind == H100}

    def outdate(self, name=None):
        """A new version of one deployment, or of all."""
        self.copies = {
            key: (replace(copy, current=copy.current and name not in (None, copy.deployment)), at)
            for key, (copy, at) in self.copies.items()
        }


@pytest.fixture
def listed(company, deployments):
    """Two H100 machines of 4 GPUs. `large` accepts no outage; `batch` and `chat` do."""
    facts = {"copy_start_s": 180, "peak_to_average": 7}  # so the ceiling is 7
    large = replace(deployments["chat-large"], name="large", **facts)
    chat = replace(large, name="chat", outage_accepted=True, priority=2)
    records = {d.name: d for d in (large, chat, replace(chat, name="batch", priority=3))}

    def make(*names, **scaler):
        rule = Scaler(mode="act", **scaler)
        return FaultyFleet(replace(company, scaler=rule), {name: records[name] for name in names})

    return make


def settle(fleet, floors, loads=None, minutes=12):
    return [fleet.step(floors, loads or {}) for _ in range(minutes)][-1]


def _plan_for_chat(fleet, seen):
    needs = {"chat-small": need_of(fleet.company, fleet.deployments["chat-small"])}
    return plan_for(fleet.company, fleet.deployments, needs, seen, "chat-small")


def machines_of(fleet, name):
    return sorted(copy.machine for copy, _ in fleet.copies.values() if copy.deployment == name)


def test_a_copy_is_added_at_70_percent_and_gets_requests_only_once_it_is_ready(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    assert machines_of(fleet, "large") == ["gpu-a", "gpu-b"]
    assert fleet.step({"large": 2}, {"large": load(1.39)}).actions == []

    plan = fleet.step({"large": 2}, {"large": load(1.41)})
    assert [type(a) for a in plan.actions] == [Start]
    for _ in range(2):  # it starts for 3 minutes
        assert fleet.step({"large": 2}, {"large": load(1.41)}).actions == []
        assert len(fleet.routes["large"].urls) == 2
    fleet.step({"large": 2}, {"large": load(1.41)})
    assert len(fleet.routes["large"].urls) == 3


def test_load_that_wobbles_around_the_limit_starts_one_copy_and_keeps_it(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    starts = 0
    for minute in range(120):
        wobble = load(1.45 if minute % 5 == 0 else 0.8, 1.45)  # low now, but not for 30 minutes
        starts += sum(isinstance(a, Start) for a in fleet.step({"large": 2}, {"large": wobble}).actions)
    assert starts == 1 and fleet.serving("large") == 3


LOW = load(0.8, 1.19)  # two copies would carry it at 60%


@pytest.fixture
def three_copies(listed):
    """Two on gpu-a and one on gpu-b, and the load needs only two."""
    fleet = listed("large")
    settle(fleet, {"large": 2}, {"large": load(2.0)})
    assert machines_of(fleet, "large") == ["gpu-a", "gpu-a", "gpu-b"]
    return fleet


@pytest.mark.parametrize(
    "requests, leaves",
    [
        ({("gpu-a", "0"): 5, ("gpu-a", "1"): 4, ("gpu-b", "0"): 6}, ("gpu-a", "1")),
        # The emptiest one is the only one on its machine, and no outage is accepted.
        ({("gpu-a", "0"): 5, ("gpu-a", "1"): 4, ("gpu-b", "0"): 0}, ("gpu-a", "1")),
    ],
)
def test_the_copy_with_the_fewest_requests_leaves_the_route_but_not_the_last_on_its_machine(
    three_copies, requests, leaves
):
    seen = three_copies.see()
    copies = tuple(replace(c, in_progress=requests[c.machine, c.devices[0]]) for c in seen.copies)
    [route] = three_copies.plan({"large": 2}, {"large": LOW}, replace(seen, copies=copies)).actions
    assert set(route.urls) == {c.url for c in copies if (c.machine, c.devices[0]) != leaves}


def test_a_copy_stops_only_when_it_is_empty_and_gone_from_every_router(three_copies):
    old = dict(three_copies.routes)
    three_copies.step({"large": 2}, {"large": LOW})
    new = three_copies.routes

    def plan(routers, requests):
        seen = three_copies.see()
        copies = tuple(replace(c, in_progress=requests) for c in seen.copies)
        return three_copies.plan({"large": 2}, {"large": LOW}, replace(seen, copies=copies, routes=routers))

    def stops(plan):
        return [action for action in plan.actions if isinstance(action, Stop)]

    assert not stops(plan((new, old), requests=0))
    without_an_answer = plan((new, None), requests=0)
    assert not stops(without_an_answer) and "a router does not answer" in without_an_answer.waits_for["large"]
    draining = plan((new, new), requests=1)
    assert draining.actions == [] and "still has requests" in draining.waits_for["large"]
    done = plan((new, new), requests=0)
    assert len(stops(done)) == len(done.actions) == 1 and not done.waits_for


def test_without_metrics_no_copy_stops(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2}, {"large": load(2.0)})
    settle(fleet, {"large": 2}, {}, minutes=60)
    assert fleet.serving("large") == 3


def test_scaling_never_uses_the_headroom_and_the_shortage_is_reported(listed):
    fleet = listed("large", "chat")
    floors = {"large": 2, "chat": 1}
    plan = settle(fleet, floors, {"large": QUIET, "chat": load(20.0)}, minutes=30)
    # 8 GPUs: each machine keeps one free for the copy of `large` that the other one would lose.
    assert fleet.free() == {"gpu-a": 1, "gpu-b": 1}
    assert fleet.serving("chat") == 4 and plan.no_room["chat"] > 0

    fleet.fail("gpu-a")
    settle(fleet, floors, {"large": QUIET, "chat": load(20.0)})
    assert fleet.serving("large") == 2


@pytest.mark.parametrize("scope, free", [("no-outage", 0), ("all", 1)])
def test_the_scope_says_whose_floors_have_headroom(listed, scope, free):
    fleet = listed("chat", "batch", headroom_scope=scope)  # both accept an outage
    settle(fleet, {"chat": 2, "batch": 1}, {"chat": QUIET, "batch": load(20.0)}, minutes=30)
    assert fleet.serving("chat") == 2
    assert fleet.free() == {"gpu-a": free, "gpu-b": free}  # for the copy of `chat` that the other machine would lose


def test_headroom_for_a_copy_with_two_gpus_is_on_one_machine(listed):
    fleet = listed("large", "chat")
    fleet.deployments["large"] = replace(fleet.deployments["large"], gpus_per_copy=2)
    fleet.deployments["chat"] = replace(fleet.deployments["chat"], peak_to_average=15)
    machine = replace(fleet.company.machines["gpu-a"], gpus=5, dedicated_gpus=tuple(range(5)))
    machines = {name: replace(machine, address=name) for name in ("gpu-a", "gpu-b", "gpu-c")}
    fleet.company = replace(fleet.company, machines=machines)
    settle(fleet, {"large": 2, "chat": 1}, {"large": QUIET, "chat": load(20.0)}, minutes=30)
    assert sorted(fleet.free().values()) == [0, 0, 2]


def test_a_copy_above_the_floor_is_itself_a_reserve_for_the_floor(listed):
    fleet = listed("large")
    small = {name: replace(fleet.company.machines[name], dedicated_gpus=(0, 1)) for name in ("gpu-a", "gpu-b")}
    fleet.company = replace(fleet.company, machines=fleet.company.machines | small)
    settle(fleet, {"large": 2}, {"large": load(2.5)}, minutes=20)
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
    assert fleet.free() == {"gpu-a": 1, "gpu-b": 1}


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
    plan = fleet.step(floors, {"batch": load(9.0), "chat": load(2.0)})
    assert [a.deployment for a in plan.actions if isinstance(a, Start)] == ["chat", "chat"]


def test_copies_started_by_hand_keep_serving_until_enough_of_the_scalers_own_copies_do(listed):
    fleet = listed("large", actions_per_minute=1)
    by_hand = "http://gpu-a.internal:8000"
    fleet.routes["large"] = Route(frozenset({by_hand}))
    seen = set()
    for _ in range(12):
        fleet.step({"large": 2}, {"large": QUIET})
        seen.add((fleet.serving("large"), by_hand in fleet.routes["large"].urls))
    assert seen == {(0, True), (1, True), (2, False)}


def test_a_copy_started_by_hand_serves_until_a_sleeping_copy_can_answer(listed, deployments):
    fleet = listed()
    fleet.deployments = {"chat-small": deployments["chat-small"]}
    by_hand = frozenset({"http://gpu-c.internal:8000"})
    fleet.routes["chat-small"] = Route(by_hand)
    for sleeping, urls in ((frozenset(), by_hand), (frozenset({"chat-small"}), frozenset())):
        seen = replace(fleet.see(), sleeping=sleeping)
        for action in _plan_for_chat(fleet, seen).actions:
            fleet.do(action)
        assert fleet.routes["chat-small"].urls == urls


@pytest.mark.parametrize(
    "name, copies, load, gpus_on_b",
    [
        ("chat", 1, QUIET, 4),
        ("large", 2, QUIET, 4),
        ("large", 3, load(1.5), 4),
        ("large", 4, load(2.5), 4),
        ("large", 2, QUIET, 1),  # its copy on gpu-b has no free GPU beside it
    ],
)
def test_a_new_version_replaces_every_copy_one_at_a_time(listed, name, copies, load, gpus_on_b):
    fleet = listed(name)
    small = replace(fleet.company.machines["gpu-b"], dedicated_gpus=tuple(range(gpus_on_b)))
    fleet.company = replace(fleet.company, machines=fleet.company.machines | {"gpu-b": small})
    floors, loads = {name: min(copies, 2)}, {name: load}
    settle(fleet, floors, loads, minutes=20)
    machines = set(machines_of(fleet, name))
    assert fleet.serving(name) == copies and len(machines) == min(copies, 2)
    fleet.outdate()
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
    floors, loads = {"large": 2, "chat": 1}, {"large": QUIET, "chat": load(2.5)}
    settle(fleet, floors, loads, minutes=30)
    assert (fleet.serving("large"), fleet.serving("chat")) == (2, 4)  # the two free GPUs are the headroom
    fleet.outdate()
    for _ in range(60):
        fleet.step(floors, loads)
        assert fleet.serving("large") >= 2 and fleet.serving("chat") >= 4
    assert all(copy.current for copy, _ in fleet.copies.values())
    assert fleet.free() == {"gpu-a": 1, "gpu-b": 1}

    loads["chat"] = load(20.0)  # more than the GPUs can serve: the new version waits, the headroom stays
    fleet.outdate()
    plan = settle(fleet, floors, loads, minutes=60)
    assert fleet.free() == {"gpu-a": 1, "gpu-b": 1} and plan.no_room["chat"]


NOTHING = load(0.0)
FLOORS = {"large": 2, "chat": 1, "batch": 0}


@pytest.fixture
def full(listed):
    """8 GPUs. All 4 planned copies of `large` and of `chat` run. `batch` shares a GPU, and gets its own when it needs
    one."""
    fleet = listed("large", "chat", "batch")
    fleet.keep_spares = {"large", "chat"}
    fleet.deployments = {name: replace(d, peak_to_average=4) for name, d in fleet.deployments.items()}
    fleet.deployments["batch"] = replace(fleet.deployments["batch"], sleep_groups=("small-1",))
    return fleet


def counts(fleet, large, chat, batch):
    """After these loads for some minutes."""
    plan = settle(fleet, FLOORS, {"large": large, "chat": chat, "batch": batch}, minutes=40)
    return {name: fleet.serving(name) for name in FLOORS}, dict(plan.no_room)


def test_spare_copies_leave_when_another_deployment_needs_their_gpus_and_come_back_after_it(full):
    assert counts(full, QUIET, QUIET, NOTHING) == ({"large": 4, "chat": 4, "batch": 0}, {})
    loads = {"large": QUIET, "chat": QUIET, "batch": load(0.5)}
    [route] = full.step(FLOORS, loads).actions  # of the less important one. Its copy ends its answers first
    assert (route.deployment, len(route.urls)) == ("chat", 3) and "batch needs its device" in route.reason
    [stop] = full.step(FLOORS, loads).actions
    [start] = full.step(FLOORS, loads).actions
    assert (stop.deployment, start.deployment) == ("chat", "batch")
    assert (stop.machine, stop.device) == (start.machine, start.devices[0])
    assert counts(full, QUIET, QUIET, load(2.0)) == ({"large": 4, "chat": 1, "batch": 3}, {})
    assert counts(full, QUIET, QUIET, NOTHING) == ({"large": 4, "chat": 4, "batch": 0}, {})


def test_a_copy_that_its_own_traffic_needs_does_not_leave(full):
    counts(full, QUIET, QUIET, NOTHING)
    lately = load(0.1, 1.7)  # `chat` was busier some minutes ago
    assert counts(full, load(2.4), lately, load(2.0)) == ({"large": 4, "chat": 3, "batch": 1}, {"batch": 2})
    without_metrics = settle(full, FLOORS, {"batch": load(2.7)})
    assert full.serving("chat") == 3 and without_metrics.no_room == {"batch": 3}


def test_a_spare_copy_stays_when_it_is_the_reserve_for_the_loss_of_a_machine(full):
    counts(full, QUIET, QUIET, NOTHING)
    # Two copies of `large` could carry its traffic. But without the others, each machine needs a free GPU for them.
    assert counts(full, QUIET, load(2.4), load(2.0)) == ({"large": 4, "chat": 4, "batch": 0}, {"batch": 3})
    full.fail("gpu-a")
    assert full.serving("large") == 2


def test_spare_copies_are_the_headroom_and_needed_ones_leave_it_free(full):
    full.deployments |= {n: replace(full.deployments[n], peak_to_average=p) for n, p in (("large", 2), ("chat", 7))}
    assert counts(full, QUIET, QUIET, NOTHING) == ({"large": 2, "chat": 6, "batch": 0}, {})
    assert counts(full, QUIET, load(4.0), NOTHING) == ({"large": 2, "chat": 6, "batch": 0}, {})
    full.fail("gpu-a")
    on_one_machine = {"large": 1}  # the copy that belongs on the other one
    assert counts(full, QUIET, QUIET, NOTHING) == ({"large": 2, "chat": 2, "batch": 0}, on_one_machine)


@pytest.mark.parametrize("lost", ["gpu-a", "gpu-b"])
def test_a_spare_copy_leaves_when_a_needed_one_takes_the_free_gpu_of_the_headroom(listed, lost):
    fleet = listed("large", "chat", "batch")
    fleet.keep_spares = {"batch"}
    fleet.deployments = {name: replace(d, peak_to_average=4) for name, d in fleet.deployments.items()}
    floors, loads = {"large": 2, "chat": 1, "batch": 1}, {"large": QUIET, "chat": QUIET, "batch": QUIET}
    settle(fleet, floors, loads)
    settle(fleet, floors, loads | {"chat": load(2.0)}, minutes=20)
    assert fleet.serving("chat") == 3
    fleet.fail(lost)
    settle(fleet, floors, loads | {"chat": load(2.0)})
    assert fleet.serving("large") == 2


def run_copies(fleet, **names_on):
    """One copy of each name, with the next GPU of the machine, ready and in the route."""
    for machine, names in names_on.items():
        for gpu, name in enumerate(names):
            fleet.do(Start(name, machine.replace("_", "-"), (str(gpu),), ""))
    fleet.minute += 5
    for name in fleet.deployments:
        urls = sorted(copy.url for copy, _ in fleet.copies.values() if copy.deployment == name)
        fleet.do(SetRoute(name, tuple(urls), ""))


def test_a_spare_copy_on_another_machine_leaves_when_the_headroom_there_is_missing(listed):
    fleet = listed("large", "chat", "batch")
    fleet.keep_spares = {"batch"}
    fleet.deployments["batch"] = replace(fleet.deployments["batch"], peak_to_average=2)
    run_copies(fleet, gpu_a=["large", "batch"], gpu_b=["large", "chat", "chat", "batch"])
    loads = {"large": QUIET, "chat": load(2.0), "batch": QUIET}
    settle(fleet, {"large": 2, "chat": 1, "batch": 1}, loads, minutes=20)
    assert fleet.serving("chat") == 3


def test_a_copy_with_two_gpus_does_not_wait_for_one_machine_after_the_other(listed):
    """While spare copies that left for it start again on the next one."""
    fleet = listed("large", "chat", "batch")
    fleet.keep_spares = {"large", "chat"}
    fleet.deployments = {name: replace(d, peak_to_average=4) for name, d in fleet.deployments.items()}
    fleet.deployments["batch"] = replace(fleet.deployments["batch"], gpus_per_copy=2)
    machine = replace(fleet.company.machines["gpu-a"], gpus=2, dedicated_gpus=(0, 1))
    machines = {name: replace(machine, address=name) for name in ("gpu-a", "gpu-b", "gpu-c", "gpu-d")}
    fleet.company = replace(fleet.company, machines=machines)
    run_copies(fleet, gpu_a=["large", "large"], gpu_b=["large"], gpu_c=["chat"], gpu_d=["large", "chat"])
    settle(fleet, {"large": 2, "chat": 1, "batch": 1}, {"large": QUIET, "chat": QUIET, "batch": QUIET}, minutes=60)
    assert fleet.serving("batch") == 1


def test_a_needed_copy_does_not_wait_beside_spare_ones(full):
    """Not even when the headroom was lost to a deployment that is new in a full pool."""
    large = full.deployments.pop("large")
    full.deployments["chat"] = replace(full.deployments["chat"], peak_to_average=8)
    settle(full, {"chat": 1, "batch": 0}, {"chat": QUIET, "batch": NOTHING})
    assert full.serving("chat") == 8
    full.deployments["large"] = large
    assert counts(full, QUIET | {"at_least": 4}, QUIET, load(1.3)) == ({"large": 4, "chat": 2, "batch": 2}, {})


def test_a_machine_that_misses_one_look_costs_no_free_gpu(full):
    full.deployments |= {n: replace(full.deployments[n], peak_to_average=p) for n, p in (("large", 2), ("chat", 7))}
    loads = {"large": QUIET, "chat": load(2.7), "batch": NOTHING}
    settle(full, FLOORS, loads)
    assert full.free() == {"gpu-a": 1, "gpu-b": 1}  # the headroom of `large`
    seen = full.see()
    here = tuple(copy for copy in seen.copies if copy.machine == "gpu-a")
    free = {place: devices for place, devices in seen.free.items() if place[0] == "gpu-a"}
    missed = replace(seen, copies=here, free=free, unsure=frozenset({"gpu-b"}))
    plan = full.plan(FLOORS, loads | {"batch": load(0.5)}, missed)
    assert not any(isinstance(action, Start) for action in plan.actions)


def test_a_needed_copy_takes_the_gpu_of_a_spare_one_rather_than_one_where_a_copy_did_not_start(full):
    full.deployments["chat"] = replace(full.deployments["chat"], peak_to_average=3)
    counts(full, QUIET, QUIET, NOTHING)
    seen = full.see()
    broken = {(machine, device) for (machine, kind), devices in seen.free.items() for device in devices if kind == H100}
    plan = full.plan(FLOORS, {"batch": load(0.5), "chat": QUIET}, replace(seen, doubtful=frozenset(broken)))
    assert len(broken) == 1 and [copy.deployment for copy in plan.leaving] == ["chat"]


@pytest.mark.parametrize("mode, leaving", [("act", 1), ("pause", 0)])
def test_with_tgs_apply_a_copy_leaves_for_another_deployment_only_when_a_scaler_starts_that_one(full, mode, leaving):
    counts(full, QUIET, QUIET, NOTHING)
    company = replace(full.company, scaler=replace(full.company.scaler, mode=mode))
    needs = full.needs(FLOORS, {"large": QUIET, "chat": QUIET, "batch": load(0.5)})
    assert len(plan_for(company, full.deployments, needs, full.see(), "chat").leaving) == leaving


def test_two_copies_share_the_gpus_that_one_spare_copy_gives_up(full):
    chat = replace(full.deployments["chat"], gpus_per_copy=2)
    full.deployments = {"chat": chat, "batch": full.deployments["batch"]}
    floors = {"chat": 1, "batch": 0}
    settle(full, floors, {"chat": QUIET, "batch": NOTHING})
    plans = [full.step(floors, {"chat": load(1.75), "batch": load(1.3)}) for _ in range(3)]
    assert [dict(plan.no_room) for plan in plans] == [{}] * 3
    assert [type(action) for plan in plans for action in plan.actions] == [SetRoute, Stop, Start, Start]


def test_on_the_last_machine_all_gpus_are_used(full):
    counts(full, QUIET, QUIET, NOTHING)
    full.fail("gpu-a")
    assert counts(full, load(2.4), QUIET, NOTHING) == ({"large": 3, "chat": 1, "batch": 0}, {"large": 1})
    del full.deployments["chat"], full.deployments["batch"]
    full.copies = {key: value for key, value in full.copies.items() if value[0].deployment == "large"}
    settle(full, {"large": 2}, {"large": QUIET})
    assert full.serving("large") == 4


def test_a_floor_without_a_free_gpu_takes_that_of_a_spare_copy(full):
    full.deployments["large"] = replace(full.deployments["large"], peak_to_average=2)
    counts(full, QUIET, QUIET, NOTHING)
    machine = full.company.machines["gpu-b"]
    [free] = full.see().free["gpu-b", H100]
    fewer = replace(machine, dedicated_gpus=tuple(gpu for gpu in machine.dedicated_gpus if gpu != int(free)))
    full.company = replace(full.company, machines=full.company.machines | {"gpu-b": fewer})
    full.fail("gpu-a")
    on_one_machine = {"large": 1}  # the copy that belongs on the other one
    assert counts(full, QUIET, QUIET, NOTHING) == ({"large": 2, "chat": 1, "batch": 0}, on_one_machine)


def test_an_update_replaces_spare_copies_when_every_gpu_is_in_use(full):
    counts(full, QUIET, QUIET, NOTHING)
    full.outdate()
    for _ in range(80):
        full.step(FLOORS, {"large": QUIET, "chat": QUIET, "batch": NOTHING})
        assert full.serving("large") >= 3 and full.serving("chat") >= 2
    assert (full.serving("large"), full.serving("chat")) == (4, 4)
    assert all(copy.current for copy, _ in full.copies.values())


def test_a_new_version_that_never_gets_ready_leaves_the_old_copies_serving(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    routes = fleet.routes["large"]
    fleet.outdate()
    for _ in range(30):
        plan = fleet.plan({"large": 2}, {"large": QUIET}, fleet.see())
        for action in plan.actions:
            if isinstance(action, Start):
                fleet.copies = {k: v for k, v in fleet.copies.items() if not v[0].current}  # it crashes at once
            else:
                fleet.do(action)
    assert fleet.routes["large"] == routes and fleet.held("large") == 2


def test_a_copy_moves_when_one_of_its_gpus_leaves_the_settings(listed):
    fleet = listed("chat")
    fleet.deployments["chat"] = replace(fleet.deployments["chat"], gpus_per_copy=2)
    settle(fleet, {"chat": 1})
    [(before, _)] = fleet.copies.values()
    machine = replace(fleet.company.machines[before.machine], dedicated_gpus=(int(before.devices[0]), 2, 3))
    fleet.company = replace(fleet.company, machines=fleet.company.machines | {before.machine: machine})
    settle(fleet, {"chat": 1})
    [(after, _)] = fleet.copies.values()
    assert before.devices[1] not in after.devices or after.machine != before.machine


def test_the_port_of_a_lost_copy_never_gets_its_clients_requests_again(listed):
    fleet = listed("chat")
    settle(fleet, {"chat": 1})
    [copy] = [copy for copy, _ in fleet.copies.values()]
    broken = replace(fleet.see(), copies=(replace(copy, state="failed"),), free={})
    actions = fleet.plan({"chat": 1}, {}, broken).actions
    assert [(type(a), getattr(a, "urls", None)) for a in actions] == [(SetRoute, ()), (Stop, None)]


def test_a_gpu_where_a_copy_did_not_start_is_the_last_choice(listed):
    fleet = listed("chat")
    seen = replace(fleet.see(), doubtful=frozenset({("gpu-a", "0")}))
    [start] = fleet.plan({"chat": 1}, {}, seen).actions
    assert (start.machine, start.devices) == ("gpu-a", ("1",))


def test_a_machine_that_missed_a_check_keeps_its_copies_and_a_failed_one_loses_them(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    seen = fleet.see()
    here = tuple(c for c in seen.copies if c.machine != "gpu-b")
    free = {("gpu-a", H100): seen.free["gpu-a", H100]}
    unsure = replace(seen, copies=here, free=free, unsure=frozenset({"gpu-b"}))
    arguments = ({"large": 2}, {"large": QUIET})
    assert fleet.plan(*arguments, unsure).actions == []

    failed = replace(unsure, unsure=frozenset(), failed=frozenset({"gpu-b"}))
    [change, start] = fleet.plan(*arguments, failed).actions
    assert change.urls == (here[0].url,) and start.machine == "gpu-a"
    # Only the scaler lost the machine: the copy there still serves its users, so it stays in the route.
    still_reached = replace(failed, reached=fleet.routes["large"].urls)
    plan = fleet.plan(*arguments, still_reached)
    assert [type(a) for a in plan.actions] == [Start]
    assert plan.waits_for == {"large": "gpu-b does not answer, but its copy still serves"}


def test_a_hand_started_copy_on_a_machine_that_tgs_does_not_use_leaves_the_route_too(listed):
    fleet = listed("large")
    fleet.routes["large"] = Route(frozenset({"http://gpu-c.internal:8000"}))  # gpu-c has no H100
    settle(fleet, {"large": 2}, {"large": QUIET})
    assert fleet.routes["large"].urls == {copy.url for copy, _ in fleet.copies.values()}


def test_a_url_leaves_the_route_when_another_deployment_has_its_port(listed):
    fleet, floors = listed("large", "chat"), {"large": 2, "chat": 1}
    settle(fleet, floors)
    fleet.copies = {place: copy for place, copy in fleet.copies.items() if copy[0].deployment == "chat"}
    fleet.routes["large"] = fleet.routes["chat"]  # a router that missed the last change
    fleet.step(floors, {})
    assert fleet.routes["large"].urls == frozenset()


def test_the_route_follows_the_settings(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})

    def changes_once():
        [route] = fleet.step({"large": 2}, {}).actions
        assert route.urls == tuple(sorted(fleet.routes["large"].urls))
        assert fleet.step({"large": 2}, {}).actions == []

    for groups in (("small-1",), ()):
        fleet.deployments = {"large": replace(fleet.deployments["large"], sleep_groups=groups)}
        changes_once()
    for change in ({"domain": "other.internal"}, {"max_body_mb": 64}):
        fleet.company = replace(fleet.company, router=replace(fleet.company.router, **change))
        changes_once()


def test_an_address_may_have_capital_letters(listed):
    fleet = listed("large")
    settle(fleet, {"large": 2})
    seen = fleet.see()
    lost = replace(seen, copies=tuple(c for c in seen.copies if c.machine != "gpu-b"), unsure=frozenset({"gpu-b"}))
    machine = replace(fleet.company.machines["gpu-b"], address="GPU-B.internal")
    fleet.company = replace(fleet.company, machines=fleet.company.machines | {"gpu-b": machine})
    assert fleet.plan({"large": 2}, {}, lost).actions == []  # the listed copy is known to be on gpu-b


def test_a_copy_that_answers_without_its_metrics_still_holds_its_gpu(listed):
    fleet = listed("large")
    fleet.step({"large": 2}, {})
    seen = fleet.see()
    mute = tuple(replace(c, state="silent", in_progress=None) for c in seen.copies)
    assert len(mute) == 2
    plan = fleet.plan({"large": 2}, {}, replace(seen, copies=mute))
    assert plan.actions == []  # neither listed nor started once more


EVENT = st.one_of(
    st.tuples(st.just("load"), st.sampled_from(["large", "chat", "batch"]), st.floats(0, 7)),  # in copies
    st.tuples(st.just("fail"), st.sampled_from(["gpu-a", "gpu-b"])),
    st.tuples(st.just("repair")),
    st.tuples(st.just("new version"), st.sampled_from(["large", "chat", "batch"])),
)
MINUTES_UNTIL_THE_NEXT = st.integers(1, 12)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    timeline=st.lists(st.tuples(EVENT, MINUTES_UNTIL_THE_NEXT), max_size=25),
    actions_per_minute=st.integers(1, 4),
    ceiling=st.integers(2, 4),
    gpus=st.integers(3, 4),
    keep_spares=st.sets(st.sampled_from(["large", "chat", "batch"])),
)
@example(  # an update and a deployment that grows took the same device from each other, without an end
    timeline=[(("load", "chat", 1.0), 1), (("new version", "chat"), 7), (("new version", "batch"), 3)]
    + [(("load", "large", 2.0), 1)],
    actions_per_minute=2,
    ceiling=3,
    gpus=4,
    keep_spares={"chat"},
)
@example(  # a spare copy left for `chat`, and started again on the other device that `chat` could have, without an end
    timeline=[(("load", "chat", 2.0), 1)],
    actions_per_minute=2,
    ceiling=4,
    gpus=4,
    keep_spares={"batch"},
)
def test_under_any_traffic_failures_and_versions_the_limits_hold_and_it_comes_to_rest(
    listed, timeline, actions_per_minute, ceiling, gpus, keep_spares
):
    fleet = listed("large", "chat", "batch", actions_per_minute=actions_per_minute)
    fleet.keep_spares = keep_spares
    fleet.deployments = {n: replace(d, peak_to_average=ceiling) for n, d in fleet.deployments.items()}
    smaller = {m: replace(fleet.company.machines[m], dedicated_gpus=tuple(range(gpus))) for m in ("gpu-a", "gpu-b")}
    fleet.company = replace(fleet.company, machines=fleet.company.machines | smaller)
    floors = {"large": 2, "chat": 1, "batch": 1}
    demand = dict.fromkeys(floors, 0.5)
    windows = {name: [] for name in floors}

    def minute():
        for name in floors:
            windows[name] = [*windows[name], demand[name]][-31:]
        before = {name: fleet.serving(name) for name in floors}
        plan = fleet.step(floors, {n: load(w[-1], max(w)) for n, w in windows.items()})
        copies = [copy for copy, _ in fleet.copies.values()]
        gpus = [(copy.machine, gpu) for copy in copies for gpu in copy.devices]
        assert len(gpus) == len(set(gpus))
        assert len({copy.url for copy in copies}) == len(copies)
        assert sum(not isinstance(a, SetRoute) for a in plan.actions) <= actions_per_minute
        for name, floor in floors.items():
            # One copy more while another one drains, and one for the second machine when no outage is accepted.
            extra = 1 if fleet.deployments[name].outage_accepted else 2
            assert fleet.held(name) <= fleet.needs(floors, {})[name].ceiling + extra
            if not fleet.down:
                assert fleet.serving(name) >= min(before[name], max(floor, plan.needed[name]))
        return plan

    settle(fleet, floors)
    for event, minutes in timeline:
        match event:
            case "load", name, copies:
                demand[name] = copies
            case "fail", machine if not fleet.down:  # the floors survive one failed machine, not two
                fleet.fail(machine)
            case ("repair",):
                fleet.down.clear()
            case "new version", name:
                fleet.outdate(name)
        for _ in range(minutes):
            minute()
    fleet.down.clear()
    for _ in range(100):
        minute()
    for _ in range(25):
        plan = minute()
        assert plan.actions == []
    assert all(copy.current or plan.no_room[copy.deployment] for copy, _ in fleet.copies.values())


RECORDS = {
    "dedicated": {"tier": "dedicated"},
    "slices": {"tier": "warm_slice", "slice": "2g.20gb"},
    "asleep": {"tier": "sleep_group"},
}


@pytest.mark.parametrize("before, after", [(b, a) for b in RECORDS for a in RECORDS if a != b])
def test_a_deployment_changes_its_tier_without_a_gap(company, deployments, before, after):
    """As `tgs apply` does it, for a deployment that also has sleeping copies."""
    machine = replace(company.machines["gpu-d"], warm_slices={6: ("2g.20gb",)})
    company = replace(company, machines=company.machines | {"gpu-d": machine})
    chat = replace(deployments["chat-small"], outage_accepted=False, copies=2)
    fleet = SimulatedFleet(company, {"chat-small": replace(chat, **RECORDS[before])})

    def step(sleeping=frozenset({"chat-small"})):
        plan = _plan_for_chat(fleet, replace(fleet.see(), sleeping=sleeping))
        for action in plan.actions:
            fleet.do(action)
        fleet.minute += 1
        return fleet.serving("chat-small")

    for _ in range(10):
        step()
    copies_before = 0 if before == "asleep" else 2
    assert fleet.serving("chat-small") == copies_before
    fleet.deployments = {"chat-small": replace(chat, **RECORDS[after])}
    if after == "asleep":  # its sleeping copies cannot answer yet
        assert [step(sleeping=frozenset()) for _ in range(5)][-1] == 1
    else:
        assert all(step() >= copies_before for _ in range(12))
    for _ in range(20):
        step()
    kind = {"dedicated": {A100}, "slices": {f"{A100} 2g.20gb"}, "asleep": set()}[after]
    held = [copy for copy, _ in fleet.copies.values()]
    assert {company.machines[c.machine].devices[c.devices[0]] for c in held} == kind
    assert len(held) == fleet.serving("chat-small") == (0 if after == "asleep" else 2)


@pytest.mark.parametrize(
    "before, copies_left",
    [("dedicated", 2), ("slices", 0)],  # it may have whole GPUs of its own while it is busy, but no slices
)
def test_only_the_scaler_takes_back_the_gpus_of_a_deployment_that_sleeps_with_copies_auto(
    company, deployments, before, copies_left
):
    machine = replace(company.machines["gpu-d"], warm_slices={6: ("2g.20gb",)})
    company = replace(company, machines=company.machines | {"gpu-d": machine})
    chat = replace(deployments["chat-small"], outage_accepted=False)
    assert chat.copies == "auto"
    fleet = SimulatedFleet(company, {"chat-small": replace(chat, **RECORDS[before])})

    def settle(record, sleeping=frozenset({"chat-small"})):
        fleet.deployments = {"chat-small": replace(chat, **RECORDS[record])}
        for _ in range(15):
            plan = _plan_for_chat(fleet, replace(fleet.see(), sleeping=sleeping))
            for action in plan.actions:
                fleet.do(action)
            fleet.minute += 1
        return [type(action) for action in plan.actions], fleet.serving("chat-small"), plan.waits_for

    assert settle(before) == ([], 2, {})
    waiting = {"chat-small": "no sleeping copy of chat-small can answer yet"} if copies_left == 0 else {}
    # The last copy stays until then, but gets no whole GPU for that time:
    assert settle("asleep", sleeping=frozenset()) == ([], max(copies_left, 1), waiting)
    assert settle("asleep") == ([], copies_left, {})
    assert fleet.held("chat-small") == copies_left


def test_a_deployment_that_may_share_gets_its_gpus_by_priority_after_all_floors(listed, deployments):
    fleet = listed("large", "chat")  # `chat` has priority 2
    fleet.deployments["asleep"] = replace(deployments["chat-small"], name="asleep", gpu_type=H100, priority=3)

    def serving(chat, asleep):
        for _ in range(80):
            needs = fleet.needs({"large": 2, "chat": 1}, {"large": QUIET, "chat": load(chat)})
            SimulatedFleet.step(fleet, needs | {"asleep": asleep})
        return fleet.serving("chat"), fleet.serving("asleep")

    busy, quiet = Need(0, 1, at_least=1), Need(0, 0)
    assert serving(chat=20.0, asleep=busy) == (4, 0)
    headroom = {"gpu-a": 1, "gpu-b": 1}  # of `large`
    assert fleet.free() == headroom
    fleet.do(Start("asleep", "gpu-c", ("4",), "in an earlier tier, on another type of GPU"))
    assert serving(chat=20.0, asleep=busy) == (4, 1) and fleet.free() == headroom
    assert serving(chat=0.2, asleep=busy) == (1, 1)
    assert serving(chat=0.2, asleep=quiet) == (1, 0)
    fleet.deployments["asleep"] = replace(fleet.deployments["asleep"], priority=1)
    assert serving(chat=20.0, asleep=busy) == (3, 1) and fleet.free() == headroom
