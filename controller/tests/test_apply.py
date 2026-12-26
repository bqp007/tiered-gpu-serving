"""`tgs apply` with pretend machines, copies and Traefik."""

from dataclasses import replace

import pytest
from world import Metrics, World

from tgs.commands.apply import LOOK_EVERY_S, NotApplied, apply
from tgs.connections.demand import Demand
from tgs.connections.observer import MachineError, Observer


class Command:
    """One `tgs apply chat-small`, after its record got other values."""

    def __init__(self, company, deployments, **changes):
        self.company = company
        self.records = deployments | {"chat-small": replace(deployments["chat-small"], **changes)}
        self.world, self.metrics = World(company, self.records), Metrics()
        self.world.in_progress = 0
        self.said, self.waits = [], 0
        self.after = {}  # by number of waits: what happens then

    def run(self, name="chat-small", confirm=True):
        observer = Observer(self.world.ask, self.world.get)
        demand = Demand(self.metrics)
        apply(self.company, self.records, name, observer, demand, lambda _: confirm, self.said.append, self._wait)

    def _wait(self, seconds):
        self.waits += 1
        assert self.waits < 1000, "it never ends"
        self.after.pop(self.waits, lambda: None)()

    def has_a_copy(self, on="gpu-c.internal", device="4", **options):
        """Of its own, and in the route."""
        url = self.world.add(on, (device,), "chat-small", **options)
        self.world.route_to(url, deployment="chat-small")
        return url

    @property
    def requests(self):
        return [request.strip() for _, request in self.world.requests]


@pytest.fixture
def command(company, deployments):
    return lambda tier, **changes: Command(company, deployments, tier=tier, **changes)


def test_a_sleeping_deployment_gets_a_copy_of_its_own(command):
    chat = command("dedicated", copies=1)
    chat.run()
    [start, *routes] = chat.world.requests
    assert start == ("gpu-d.internal", "start chat-small 4")  # the fuller machine
    assert {address for address, _ in routes} == {"router-1.internal", "router-2.internal"}
    assert {request for _, request in routes} == {"route chat-small http://gpu-d.internal:9040"}
    assert "copies of its own after: 1 on A100-80GB" in chat.said[0] and chat.said[-1] == "chat-small: done"


def test_with_copies_auto_all_planned_copies_start(command):
    chat = command("dedicated", copies="auto")  # its peak is twice the average
    chat.run()
    assert "copies of its own after: 2 on A100-80GB" in chat.said[0]
    urls = "http://gpu-c.internal:9040 http://gpu-d.internal:9040"
    assert chat.requests == ["start chat-small 4"] * 2 + [f"route chat-small {urls}"] * 2


def test_it_is_not_done_with_a_part_of_the_planned_copies(command):
    chat = command("dedicated", copies="auto")
    ask = chat.world.ask

    def ask_without_the_image_on_one_machine(user, address, request):
        if address == "gpu-c.internal" and request.startswith("start"):
            raise MachineError(f"{address}: no such image")
        return ask(user, address, request)

    chat.world.ask = ask_without_the_image_on_one_machine
    with pytest.raises(NotApplied, match="gpu-c.internal: no such image"):
        chat.run()


def test_a_copy_goes_when_the_deployment_sleeps_again(command):
    chat = command("sleep_group", copies=1)
    chat.has_a_copy()
    chat.run()
    assert "after: none, it sleeps" in chat.said[0]
    assert chat.world.requests[-1] == ("gpu-c.internal", "stop chat-small 4")  # after both routers let it go
    assert chat.requests[:-1] == ["route chat-small"] * 2


def test_with_copies_auto_a_copy_goes_only_when_the_deployment_is_quiet_enough_to_share(command):
    chat = command("sleep_group", copies="auto")
    chat.has_a_copy()
    chat.metrics.busy["chat-small"] = 31
    chat.run()
    assert chat.requests == [] and "1 on A100-80GB, while it is new or was lately too busy to share" in chat.said[0]
    chat.metrics.busy["chat-small"] = 0
    chat.run()
    assert chat.requests[-1] == "stop chat-small 4"


def test_a_new_deployment_can_sleep_without_a_free_gpu_for_its_planned_copies(command):
    chat = command("sleep_group", copies="auto")
    chat.metrics.new = True
    _full(chat.world)
    chat.run()
    assert chat.requests == [] and chat.said[-1] == "chat-small: done"


@pytest.fixture
def beside_spares(command):
    """The planned copies of `chat-large` hold all three A100 GPUs here, and its traffic needs one."""
    chat = command("dedicated", copies=1)
    facts = {"gpu_type": "A100-80GB", "outage_accepted": True, "peak_to_average": 3, "priority": 3}
    chat.records["chat-large"] = replace(chat.records["chat-large"], **facts)
    chat.world = World(chat.company, chat.records)
    places = (("gpu-c", "4"), ("gpu-c", "5"), ("gpu-d", "4"))
    chat.world.route_to(*(chat.world.add(f"{machine}.internal", (gpu,)) for machine, gpu in places))
    chat.metrics.rps["chat-large"] = 1.0
    return chat


def test_a_spare_copy_of_another_deployment_leaves_for_it(beside_spares):
    chat = beside_spares
    chat.world.in_progress = 2
    chat.after[2] = lambda: setattr(chat.world, "in_progress", 0)  # the copy ends its answers first
    chat.run()
    assert chat.requests == [
        *["route chat-large http://gpu-c.internal:9050 http://gpu-d.internal:9040"] * 2,
        "stop chat-large 4",
        "start chat-small 4",
        *["route chat-small http://gpu-c.internal:9040"] * 2,
    ]
    assert "  wait: chat-large gives up the copy on gpu-c, device 4" in chat.said


def test_without_metrics_no_copy_of_another_deployment_leaves(beside_spares):
    beside_spares.metrics.silent = True
    with pytest.raises(
        NotApplied, match="no room .* Without metrics, no spare copy of another .* can leave: no answer"
    ):
        beside_spares.run()
    assert beside_spares.requests == []


@pytest.mark.parametrize("has_a_gpu", [True, False])
def test_it_waits_until_a_sleeping_copy_can_answer(command, has_a_gpu):
    chat = command("sleep_group", copies=1)
    if has_a_gpu:
        chat.has_a_copy()
    answering = set(chat.world.up)
    chat.world.up.clear()
    chat.after[60] = lambda: chat.world.up.update(answering)
    chat.run()
    assert chat.waits >= 60 and "  wait: no sleeping copy of chat-small can answer yet" in chat.said
    assert ("stop chat-small 4" in chat.requests) == has_a_gpu


def test_it_gives_up_when_nothing_changes_for_longer_than_a_copy_may_take(command, company):
    chat = command("sleep_group", copies=1)
    chat.has_a_copy()
    chat.world.up.clear()
    with pytest.raises(NotApplied, match="no sleeping copy of chat-small can answer yet.*still serves"):
        chat.run()
    assert chat.requests == []
    assert chat.waits * LOOK_EVERY_S == 60 * (
        company.scaler.start_timeout_minutes + company.scaler.failed_after_minutes
    )


def test_the_old_copy_stays_while_a_router_does_not_answer(command):
    chat = command("sleep_group", copies=1)
    chat.has_a_copy()
    chat.after[1] = lambda: chat.world.silent.add("router-2.internal")  # both have the new route by then
    with pytest.raises(NotApplied, match="a router does not answer, so the old copies stay"):
        chat.run()
    assert not any(request.startswith("stop") for request in chat.requests)


def test_a_router_that_ignores_the_new_route_ends_it_with_the_reason(command):
    chat = command("dedicated", copies=1)
    ask = chat.world.ask

    def ask_a_router_that_ignores_its_files(user, address, request):
        before = dict(chat.world.routes["router-2.internal"])
        answer = ask(user, address, request)
        chat.world.routes["router-2.internal"] = before
        return answer

    chat.world.ask = ask_a_router_that_ignores_its_files
    with pytest.raises(NotApplied, match="no effect after 12 tries: route of chat-small: http://gpu-d"):
        chat.run()
    assert len([line for line in chat.said if "route of" in line]) == 1


def test_it_is_not_done_while_a_new_copy_does_not_answer(command):
    chat = command("dedicated", copies=1)
    chat.has_a_copy(age_minutes=20)
    new = chat.world.add("gpu-d.internal", ("4",), "chat-small", age_minutes=20)
    chat.world.silent.add(new)
    chat.after[3] = lambda: chat.world.silent.clear()
    chat.run()
    assert "  wait: the copy on gpu-d, device 4, does not answer" in chat.said
    assert chat.requests[-1] == "stop chat-small 4" and chat.said[-1] == "chat-small: done"


@pytest.mark.parametrize("tier, devices", [("sleep_group", ["4"]), ("dedicated", ["4", "5"])])
def test_it_is_not_done_while_the_requests_of_a_copy_that_has_to_go_are_unknown(command, tier, devices):
    chat = command(tier, copies=1)
    urls = [chat.has_a_copy(device=device) for device in devices]
    chat.world.route_to(*urls, deployment="chat-small")
    chat.world.silent |= {f"{url}/metrics" for url in urls}
    chat.after[2] = chat.world.silent.clear
    chat.run()
    assert len(chat.world.copies["gpu-c.internal"]) == len(devices) - 1 and chat.said[-1] == "chat-small: done"
    assert any("device 4, does not say how many requests it has" in line for line in chat.said)


def test_it_is_not_done_while_the_machine_of_an_old_copy_does_not_answer(command):
    chat = command("sleep_group", copies=1)
    chat.has_a_copy()
    chat.after[1] = lambda: chat.world.silent.add("gpu-c.internal")  # the copy has left the route by then
    chat.after[3] = chat.world.silent.clear
    chat.run()
    assert "  wait: gpu-c does not answer" in chat.said
    assert chat.requests[-1] == "stop chat-small 4" and chat.said[-1] == "chat-small: done"


@pytest.mark.parametrize("tier, step", [("dedicated", "start"), ("sleep_group", "stop")])
def test_a_step_that_the_scaler_has_just_done_is_done(command, tier, step):
    chat = command(tier, copies=1)
    if step == "stop":
        chat.has_a_copy()
    ask = chat.world.ask

    def ask_after_the_scaler(user, address, request):
        answer = ask(user, address, request)
        if request.startswith(step):
            raise MachineError(f"{address}: refused, nothing to {step}")
        return answer

    chat.world.ask = ask_after_the_scaler
    chat.run()
    assert chat.said[-1] == "chat-small: done"
    assert sum(request.startswith(step) for request in chat.requests) == 1


def test_a_step_that_a_machine_refuses_ends_it_with_the_reason(command):
    chat = command("dedicated", copies=1)
    ask = chat.world.ask

    def ask_a_machine_that_starts_nothing(user, address, request):
        if request.startswith("start"):
            raise MachineError(f"{address}: no such image")
        return ask(user, address, request)

    chat.world.ask = ask_a_machine_that_starts_nothing
    with pytest.raises(NotApplied, match="gpu-d.internal: no such image. Every copy in the route still serves"):
        chat.run()
    assert chat.waits == 1


def test_it_asks_before_it_waits(command):
    chat = command("sleep_group", copies=1)
    chat.has_a_copy()
    chat.world.up.clear()  # so there is nothing to do yet
    with pytest.raises(NotApplied, match="nothing changed"):
        chat.run(confirm=False)
    assert chat.waits == 0


def test_a_lost_machine_does_not_stop_the_others_from_changing(command):
    chat = command("dedicated", copies=1)
    chat.world.silent.add("gpu-c.internal")  # it could run the copy too
    chat.run()
    assert chat.requests[0] == "start chat-small 4" and chat.said[-1] == "chat-small: done"


def _full(world):
    world.busy = {"gpu-c.internal": ["4", "5"], "gpu-d.internal": ["4"]}


def _full_or_silent(world):
    _full(world)
    world.silent.add("gpu-c.internal")


def _old_files(world):
    world.settings["gpu-c.internal"]["devices"] = {"4": 9040}


@pytest.mark.parametrize(
    "before, options, message",
    [
        (None, {"confirm": False}, "nothing changed"),
        (_full, {}, "no room for 1 more x A100-80GB. Nothing changed$"),
        (_full_or_silent, {}, "no room .* Nothing changed. These machines do not answer: gpu-c$"),
        (_old_files, {}, "nothing changed. gpu-c.internal.*not up to date: devices"),
        (lambda world: world.silent.add("router-1.internal"), {}, "nothing changed. router-1.internal: .*no answer"),
        (
            lambda world: world.silent.add("http://router-1.internal:8080/api"),
            {},
            "nothing changed. .* router-1.internal$",
        ),
        (None, {"name": "docs-search"}, "no `copies` in its record"),
        (None, {"name": "chat-smal"}, "no record has the name chat-smal"),
    ],
)
def test_when_it_cannot_reach_its_goal_it_changes_nothing(command, before, options, message):
    chat = command("dedicated", copies=1)
    if before:
        before(chat.world)
    with pytest.raises(NotApplied, match=message):
        chat.run(**options)
    assert chat.requests == []


def test_a_new_copy_that_does_not_start_is_removed_and_reported(command):
    chat = command("dedicated", copies=1)

    def crash():
        chat.world.copies["gpu-d.internal"][0]["state"] = "stopped"

    chat.after[1] = crash
    with pytest.raises(NotApplied, match="new copy on gpu-d did not get ready(.|\n)*its last words"):
        chat.run()
    assert chat.requests == ["start chat-small 4", "stop chat-small 4"]
