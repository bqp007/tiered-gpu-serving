"""`tgs check --connections` with pretend machines, against Prometheus' HTTP interface."""

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tiered_gpu_serving.connections import check
from tiered_gpu_serving.scaler.observe import MachineError

MACHINE = {"gpus": [0, 1, 2, 3], "compose_files": {"chat-large": "compose.yaml"}}
ROUTER = {"routes": ["chat-large"], "backends": ["gpu-a.internal", "gpu-b.internal"]}


class Prometheus(BaseHTTPRequestHandler):
    """Knows two of the three deployments and all machines, and asks for a token."""

    def do_GET(self):
        self.send_response(200 if self.headers["Authorization"] == "Bearer right" else 401)
        self.end_headers()
        labels = [{"model_name": "chat-large"}, {"model_name": "chat-small"}]
        if "Hostname" in self.path:
            labels = [{"Hostname": name, "gpu": "0"} for name in ("gpu-a", "gpu-b", "gpu-c")]
        self.wfile.write(json.dumps({"data": {"result": [{"metric": m, "value": [0, "1"]} for m in labels]}}).encode())

    def log_message(self, *_):
        pass


@pytest.fixture
def problems(company, deployments, tmp_path):
    server = HTTPServer(("127.0.0.1", 0), Prometheus)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    token = tmp_path / "token"

    def run(machines, get=lambda url: "{}", password="right"):
        def ask(user, address, request):
            if isinstance(machines[address], str):
                raise MachineError(machines[address])
            return machines[address]

        token.write_text(f"{password}\n")
        source = replace(company.prometheus, url=f"http://127.0.0.1:{server.server_port}", token_file=str(token))
        found = check(replace(company, prometheus=source), deployments, ask, get)
        return {checked: problem for checked, problem in found if problem}

    yield run
    server.shutdown()


GOOD = dict.fromkeys(("gpu-a.internal", "gpu-b.internal"), MACHINE) | {f"router-{i}.internal": ROUTER for i in (1, 2)}


def test_each_connection_problem_is_named(problems):
    broken = GOOD | {"gpu-b.internal": "Permission denied (publickey)"}
    broken["router-2.internal"] = ROUTER | {"backends": ["gpu-a.internal"]}
    assert problems(broken, get=lambda url: None if "router-1" in url else "{}") == {
        "Prometheus: requests_per_second": "has no data for search-rerank",
        "Prometheus: requests_in_progress": "has no data for search-rerank",
        "GPU machine gpu-b: tgs-machine": "Permission denied (publickey)",
        "router router-1.internal: Traefik's API": "no answer at http://router-1.internal:8080",
        "router router-2.internal: tgs-machine": "machine.json: backends lacks gpu-b.internal",
    }


def test_a_wrong_token_is_named(problems):
    found = problems(GOOD, password="wrong")
    assert len(found) == 4 and all("401" in problem for problem in found.values())
