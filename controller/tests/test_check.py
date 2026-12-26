"""`tgs check --connections` with pretend machines, against Prometheus' HTTP interface."""

from dataclasses import replace

import pytest
from world import World

from tgs.commands.check import everything
from tgs.connections.observer import Observer


@pytest.fixture
def world(company, deployments):
    """The four planned copies of `chat-large` run and serve; `chat-small` sleeps."""
    world = World(company, deployments)
    urls = [world.add(f"gpu-{m}.internal", (gpu,)) for m in "ab" for gpu in "01"]
    world.route_to(*urls)
    world.up |= set(urls)
    return world


@pytest.fixture
def problems(company, deployments, world, prometheus, tmp_path):
    """Prometheus knows three of the four deployments, and asks for a token."""
    known = ("chat-large", "chat-small", deployments["docs-search"].prometheus_name)
    prometheus.token, prometheus.deployments = "right", known
    file = tmp_path / "token"

    def run(token="right"):
        file.write_text(f"{token}\n")
        source = replace(company.prometheus, url=prometheus.url, token_file=str(file))
        found = everything(replace(company, prometheus=source), deployments, Observer(world.ask, world.get))
        return {checked: problem for checked, problem in found if problem}

    return run


QUERIES = ("requests_per_second", "requests_in_progress", "wait_in_copy_s", "copies")
SEARCH = {f"Prometheus: {name}": "has no data for search-rerank" for name in QUERIES}


def test_each_connection_problem_is_named(problems, world):
    assert problems() == SEARCH
    world.silent |= {"gpu-c.internal", "http://router-1.internal:8080/api"}
    world.settings["router-2.internal"]["backends"] = ["gpu-a.internal"]
    world.up.remove("http://gpu-d.internal:9000")
    assert problems() == SEARCH | {
        "gpu-c.internal: tgs-machine": "gpu-c.internal: no answer",
        "gpu-c.internal: list of copies": "gpu-c.internal: no answer",
        "router-1.internal: Traefik's API": "no answer at http://router-1.internal:8080",
        "router-2.internal: tgs-machine": "run `tgs files` and copy its folder there: not up to date: backends",
        "router-2.internal: sleep groups": "these copies cannot answer: chat-small-1, search-rerank-2",
    }


def test_a_compose_file_of_a_team_only_has_to_be_there(company, deployments, prometheus):
    records = deployments | {"chat-large": replace(deployments["chat-large"], compose_file="/srv/chat.yaml")}
    company = replace(company, prometheus=replace(company.prometheus, url=prometheus.url))
    world = World(company, records)

    def files_not_up_to_date():
        found = everything(company, records, Observer(world.ask, world.get))
        return {problem.split(": ")[-1] for what, problem in found if problem and what.endswith("tgs-machine")}

    assert files_not_up_to_date() == set()
    del world.versions["chat-large"]
    assert files_not_up_to_date() == {"/srv/chat.yaml"}


def test_a_wrong_token_is_named(problems):
    found = problems(token="wrong")
    assert len(found) == 6 and all("401" in problem for problem in found.values())


def test_what_runs_is_compared_with_the_records(problems, world):
    world.copies["gpu-b.internal"][0]["current"] = False
    world.add("gpu-d.internal", ("4",), deployment="old-model")
    assert problems() == SEARCH | {
        "chat-large: copies": "differ from its record: run `tgs apply chat-large`",
        "copies without `copies` in a record": "still run: `tgs remove <name>` stops them, or add `copies` to the "
        "record: old-model",
    }


def test_a_missing_copy_without_a_free_device_is_a_difference_too(problems, world):
    world.copies["gpu-b.internal"].clear()
    world.route_to("http://gpu-a.internal:9000")
    world.busy = {"gpu-a.internal": ["1", "2", "3"], "gpu-b.internal": ["0", "1", "2", "3"]}
    assert problems() == SEARCH | {"chat-large: copies": "differ from its record: run `tgs apply chat-large`"}


def test_what_no_step_can_hurry_is_named(problems, world):
    url = "http://gpu-b.internal:9000"
    world.silent.add(url)
    world.up.remove(url)
    assert problems() == SEARCH | {"chat-large: copies": "the copy on gpu-b, device 0, does not answer"}
