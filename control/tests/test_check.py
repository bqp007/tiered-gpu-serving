"""`tgs check --connections` with pretend machines, against Prometheus' HTTP interface."""

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from world import World

from tgs.check import everything, machines
from tgs.fleet import Observer


class Prometheus(BaseHTTPRequestHandler):
    """Knows all machines and three of the four deployments, and asks for a token."""

    def do_GET(self):
        self.send_response(200 if self.headers["Authorization"] == "Bearer right" else 401)
        self.end_headers()
        labels = [{"model_name": name} for name in ("chat-large", "chat-small", "docs-search")]
        if "Hostname" in self.path:
            labels = [{"Hostname": name, "gpu": "0"} for name in ("gpu-a", "gpu-b", "gpu-c", "gpu-d")]
        self.wfile.write(json.dumps({"data": {"result": [{"metric": m, "value": [0, "1"]} for m in labels]}}).encode())

    def log_message(self, *_):
        pass


@pytest.fixture
def world(company, deployments):
    """Two copies of `chat-large` run and serve; `chat-small` sleeps."""
    world = World(company, deployments)
    urls = [world.add(f"gpu-{m}.internal") for m in "ab"]
    world.route_to(*urls)
    world.up |= set(urls)
    return world


@pytest.fixture
def problems(company, deployments, world, tmp_path):
    server = HTTPServer(("127.0.0.1", 0), Prometheus)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    token = tmp_path / "token"

    def run(password="right"):
        token.write_text(f"{password}\n")
        source = replace(company.prometheus, url=f"http://127.0.0.1:{server.server_port}", token_file=str(token))
        found = everything(replace(company, prometheus=source), deployments, Observer(world.ask, world.get))
        return {checked: problem for checked, problem in found if problem}

    yield run
    server.shutdown()


SEARCH = {f"Prometheus: requests_{n}": "has no data for search-rerank" for n in ("per_second", "in_progress")}


def test_each_connection_problem_is_named(problems, world):
    assert problems() == SEARCH
    world.silent |= {"gpu-c.internal", "http://router-1.internal:8080/api"}
    world.settings["router-2.internal"]["backends"] = ["gpu-a.internal"]
    world.up.remove("http://gpu-d.internal:9000")
    assert problems() == SEARCH | {
        "gpu-c.internal: tgs-machine": "gpu-c.internal: no answer",
        "router-1.internal: Traefik's API": "no answer at http://router-1.internal:8080",
        "router-2.internal: tgs-machine": "run `tgs files` and copy its folder there: not up to date: backends",
        "router-2.internal: sleep groups": "these copies cannot answer: chat-small-1, search-rerank-2",
    }


def test_a_compose_file_of_a_team_only_has_to_be_there(company, deployments):
    records = deployments | {"chat-large": replace(deployments["chat-large"], compose_file="/srv/chat.yaml")}
    world = World(company, records)
    assert not any(problem for _, problem in machines(company, records, world.ask))
    del world.versions["chat-large"]
    assert {problem.split(": ")[-1] for _, problem in machines(company, records, world.ask) if problem} == {
        "/srv/chat.yaml"
    }


def test_a_wrong_token_is_named(problems):
    found = problems(password="wrong")
    assert len(found) == 4 and all("401" in problem for problem in found.values())


def test_what_runs_is_compared_with_the_records(problems, world):
    world.copies["gpu-b.internal"][0]["current"] = False
    world.add("gpu-d.internal", ("4",), deployment="old-model")
    assert problems() == SEARCH | {
        "chat-large: copies": "differ from its record: run `tgs apply chat-large`",
        "copies without `copies` in a record": "still run, and nothing here stops them: old-model",
    }
