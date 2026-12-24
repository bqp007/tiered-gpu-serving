import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from tiered_gpu_serving.settings import load_company, load_deployments

EXAMPLES = Path(__file__).parent.parent / "config"


@pytest.fixture
def company():
    return load_company(EXAMPLES / "company.example.yaml")


@pytest.fixture
def deployments(company):
    return load_deployments(EXAMPLES / "deployments.example.yaml", company)


class FakePrometheus(BaseHTTPRequestHandler):
    """2 RPS for each example deployment, all the time, and one GPU per machine."""

    def do_GET(self):
        url = urlparse(self.path)
        asked = {key: values[0] for key, values in parse_qs(url.query).items()}
        names = ("chat-large", "chat-small", "search-rerank")
        status, result = 200, []
        if url.path == "/api/v1/query_range":
            start, end, step = (float(asked[key]) for key in ("start", "end", "step"))
            points = round((end - start) / step) + 1
            values = [[start + i * step, "2"] for i in range(points)]
            result = [{"metric": {"model_name": name}, "values": values} for name in names]
            status = 200 if points <= 11_000 else 422  # Prometheus' limit
        else:
            value = "0.25" if "GPU_UTIL" in asked["query"] else "12"
            labels = [{"Hostname": host, "gpu": "0"} for host in ("gpu-c", "somebody-elses-machine")]
            result = [{"metric": metric, "value": [0, value]} for metric in labels]
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps({"data": {"result": result}}).encode())

    def log_message(self, *_):
        pass


@pytest.fixture
def prometheus_url():
    server = HTTPServer(("127.0.0.1", 0), FakePrometheus)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
