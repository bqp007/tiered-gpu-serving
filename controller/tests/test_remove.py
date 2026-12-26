"""`tgs remove` with pretend machines, copies and Traefik."""

import pytest
from world import World

from tgs.commands.remove import LOOK_EVERY_S, NotRemoved, remove
from tgs.connections.observer import Observer


class Command:
    """`tgs remove chat-small`, after its record was deleted. It has a copy of its own on gpu-c."""

    def __init__(self, company, deployments):
        self.company, self.records = company, {n: d for n, d in deployments.items() if n != "chat-small"}
        self.world = World(company, deployments)
        self.world.route_to(self.world.add("gpu-c.internal", ("4",), "chat-small"), deployment="chat-small")
        self.world.in_progress = 0
        self.said, self.waits = [], 0
        self.while_asking = lambda: None  # what happens before the operator says yes

    def run(self, name="chat-small", confirm=True):
        observer = Observer(self.world.ask, self.world.get)

        def answer(_):
            self.while_asking()
            return confirm

        remove(self.company, self.records, name, observer, answer, self.said.append, self._wait)

    def _wait(self, seconds):
        self.waits += 1
        self.world.in_progress = max(0, self.world.in_progress - 1)

    @property
    def requests(self):
        return [request for _, request in self.world.requests]


@pytest.fixture
def command(company, deployments):
    return Command(company, deployments)


def test_the_route_goes_first_and_a_copy_ends_its_answers(command):
    command.world.in_progress = 3
    command.run()
    assert command.requests == ["unroute chat-small"] * 2 + ["stop chat-small 4"] and command.waits == 3
    assert not any("chat-small" in routes for routes in command.world.routes.values())


def test_answers_that_began_after_the_question_or_cannot_be_counted_are_not_cut(command):
    [url] = command.world.routes["router-1.internal"]["chat-small"]

    def requests_come():
        command.world.in_progress = 5
        command.world.silent.add(f"{url}/metrics")

    def wait(seconds, waits=command._wait):
        waits(seconds)
        if command.waits == 2:
            command.world.silent.clear()

    command.while_asking, command._wait = requests_come, wait
    command.run()
    assert command.waits == 5 and command.requests[-1] == "stop chat-small 4"


def test_an_endless_answer_holds_a_copy_only_as_long_as_the_longest_restart_limit(command):
    command.world.in_progress = 10_000
    command.run()
    assert command.waits == command.company.max_restart_limit_s / LOOK_EVERY_S
    assert command.requests[-1] == "stop chat-small 4"


def test_a_deployment_with_a_record_stays(command):
    with pytest.raises(NotRemoved, match="chat-large still has a record"):
        command.run("chat-large")
    with pytest.raises(NotRemoved, match="nothing changed"):
        command.run(confirm=False)
    assert command.requests == []


def test_what_does_not_answer_is_named_and_can_be_done_later(command):
    command.world.silent = {"gpu-d.internal"}
    with pytest.raises(NotRemoved, match="gpu-d did not answer, and may still run a copy"):
        command.run()
    command.world.silent = {"router-2.internal"}
    with pytest.raises(NotRemoved, match="router-2.internal: no answer. Run the command again"):
        command.run()
    command.world.silent = set()
    command.run()
    assert command.said[-1].startswith("chat-small: removed")
