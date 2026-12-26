import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from tgs.settings import load_company, load_deployments

EXAMPLES = Path(__file__).parent / "settings"


@pytest.fixture
def company():
    return load_company(EXAMPLES / "company.example.yaml")


@pytest.fixture
def deployments(company):
    return load_deployments(EXAMPLES / "deployments.example.yaml", company)


class FakePrometheus(BaseHTTPRequestHandler):
    """2 RPS for each deployment that it knows, all the time, that wait 2 s, and one GPU per machine. It may ask for a
    token."""

    deployments = ("chat-large", "chat-small", "search-rerank", "Qwen/Qwen3-Embedding-0.6B")
    machines = ("gpu-a", "gpu-b", "gpu-c", "gpu-d", "somebody-elses-machine")
    token = None

    def do_GET(self):
        if self.token and self.headers["Authorization"] != f"Bearer {self.token}":
            self.send_response(401)
            self.end_headers()
            return
        url = urlparse(self.path)
        asked = {key: values[0] for key, values in parse_qs(url.query).items()}
        status, result = 200, []
        if url.path == "/api/v1/query_range":
            start, end, step = (float(asked[key]) for key in ("start", "end", "step"))
            points = round((end - start) / step) + 1
            value = "2" if "rate(" in asked["query"] else "0"
            values = [[start + i * step, value] for i in range(points)]
            result = [{"metric": {"model_name": name}, "values": values} for name in self.deployments]
            status = 200 if points <= 11_000 else 422  # Prometheus' limit
        else:
            value = "0.25" if "GPU_UTIL" in asked["query"] else "12"
            labels = [{"model_name": name} for name in self.deployments]
            if "Hostname" in asked["query"]:
                labels = [{"Hostname": host, "gpu": "0"} for host in self.machines]
            result = [{"metric": metric, "value": [0, value]} for metric in labels]
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps({"data": {"result": result}}).encode())

    def log_message(self, *_):
        pass


@pytest.fixture
def prometheus():
    """The class of its answers. `url` is where it runs."""

    class Answers(FakePrometheus):
        url: str

    server = HTTPServer(("127.0.0.1", 0), Answers)
    Answers.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Answers
    server.shutdown()
