"""The files of router/ and the copy list on a real Traefik in Docker."""

import http.server
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tiered_gpu_serving.scaler.observe import _copy_lists, _healthy_urls, http_get
from tiered_gpu_serving.sleepgroup import route_file

IMAGE = "traefik:v3.8.3"  # as in router/compose.yaml
HELPER = Path(__file__).parent.parent / "machine-helper" / "tgs-machine"
STATIC = Path(__file__).parent.parent / "router" / "traefik.yaml"


def _docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def _no_image() -> bool:
    return shutil.which("docker") is None or _docker("image", "inspect", IMAGE).returncode != 0


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(_no_image(), reason=f"needs Docker and {IMAGE}"),
]


class Backend(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        time.sleep(self.server.delay_s)
        body = json.dumps({"copy": self.server.server_port, "key": self.headers.get("Authorization")}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


@pytest.fixture
def backends():
    servers = [http.server.ThreadingHTTPServer(("0.0.0.0", 0), Backend) for _ in range(2)]
    for server in servers:
        server.delay_s = 0
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield servers
    for server in servers:
        server.shutdown()


@pytest.fixture
def traefik(tmp_path):
    routes = tmp_path / "routes"
    routes.mkdir()
    mounts = ["-v", f"{STATIC}:/etc/traefik/traefik.yaml:ro", "-v", f"{routes}:/etc/traefik/routes:ro"]
    started = _docker("run", "-d", "--rm", "-p", "127.0.0.1::80", "-p", "127.0.0.1::8080", *mounts, IMAGE)
    assert started.returncode == 0, started.stderr
    container = started.stdout.strip()
    ports = [_docker("port", container, port).stdout.strip().rsplit(":", 1)[1] for port in ("80", "8080")]
    yield routes, *(f"http://127.0.0.1:{port}" for port in ports)
    _docker("stop", "-t", "1", container)


def rawdata(api):
    return json.loads(http_get(f"{api}/api/rawdata") or "{}")  # nothing while it starts


def post(url, host, path="/v1/completions"):
    request = urllib.request.Request(url + path, b"{}", {"Host": host, "Authorization": "Bearer client"})
    try:
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.status, json.load(answer)
    except urllib.error.HTTPError as error:
        return error.code, None


def route(routes, name, limit, url):
    """Write the file with the real tgs-machine."""
    backends = ["host.docker.internal"]
    config = {"route_dir": str(routes), "domain": "models.test", "routes": [name], "backends": backends}
    settings = routes.parent / "machine.json"
    settings.write_text(json.dumps(config))
    env = os.environ | {"TGS_MACHINE_CONFIG": str(settings), "SSH_ORIGINAL_COMMAND": f"route {name} {limit} {url}"}
    subprocess.run([HELPER], env=env, check=True, capture_output=True)


def wait_for(check, seconds=15):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "Traefik did not take the change"
        time.sleep(0.2)


def test_traefik_follows_the_copy_list_and_answers_the_excess_with_429(traefik, backends):
    routes, web, api = traefik
    urls = [f"http://host.docker.internal:{server.server_port}" for server in backends]

    def seen():
        return _copy_lists(rawdata(api)).get("chat")

    route(routes, "chat", 2, urls[0])
    wait_for(lambda: seen() and seen().urls == {urls[0]})
    assert seen().limit == 2
    wait_for(lambda: urls[0] in _healthy_urls(rawdata(api)))
    assert post(web, "chat.models.test")[1]["copy"] == backends[0].server_port
    assert post(web, "chat.models.test", "/sleep")[0] == 404  # vLLM's sleep calls are not reachable
    assert post(web, "other.models.test")[0] == 404

    backends[0].delay_s = 1
    with ThreadPoolExecutor(6) as pool:
        codes = sorted(code for code, _ in pool.map(lambda _: post(web, "chat.models.test"), range(6)))
    assert codes == [200, 200, 429, 429, 429, 429]
    backends[0].delay_s = 0

    route(routes, "chat", 2, urls[1])
    wait_for(lambda: seen().urls == {urls[1]})
    assert post(web, "chat.models.test")[1]["copy"] == backends[1].server_port

    route(routes, "chat", 2, "")  # no copy is left
    wait_for(lambda: seen().urls == set())
    assert post(web, "chat.models.test")[0] == 503


def test_a_sleep_group_member_gets_its_own_key_whatever_the_client_sends(traefik, backends):
    routes, web, api = traefik
    url = f"http://host.docker.internal:{backends[0].server_port}"
    (routes / "small.yaml").write_text(route_file("small", "models.test", url, "sk-small"))
    wait_for(lambda: "small" in _copy_lists(rawdata(api)))
    assert post(web, "small.models.test")[1]["key"] == "Bearer sk-small"
