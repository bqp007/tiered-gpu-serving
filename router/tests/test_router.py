"""The routes that `tgs files` and tgs-machine write, on a real Traefik in Docker."""

import http.client
import http.server
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from tgs.commands.files import machine_files
from tgs.connections.observer import http_get, traefik_state
from tgs.connections.routes import healthy_urls, read, wanted
from tgs.settings import Capacity, Machine, SleepGroup

IMAGE = "traefik:v3.8.3"  # as in router/compose.yaml
SCRIPT = Path(__file__).parents[2] / "controller/tgs-machine"
STATIC = Path(__file__).parent.parent / "traefik.yaml"


def _docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def _no_docker() -> bool:
    return shutil.which("docker") is None or _docker("info").returncode != 0


pytestmark = [pytest.mark.integration, pytest.mark.skipif(_no_docker(), reason="needs Docker")]


class Backend(http.server.BaseHTTPRequestHandler):
    """Answers like tgs-gpu. `busy`: a request here would make a busy model pause."""

    def do_GET(self):
        self.send_response(self.server.health)
        self.end_headers()

    def do_POST(self):
        size = len(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        time.sleep(self.server.delay_s)
        keys = [self.headers[name] for name in ("X-Sleep-Group-Key", "Authorization")]
        answer = {"copy": self.server.server_port, "keys": keys, "size": size}
        body = json.dumps(answer).encode()
        status = 503 if self.server.busy and self.headers["X-Tgs-If-Free"] else self.server.status
        self.server.answers.append(status)
        self.send_response(status)
        if status in (429, 503):
            self.send_header("Retry-After", "5")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


@pytest.fixture
def backends():
    """On the ports of GPU 0, 1 and 2 of one machine."""
    with http.server.HTTPServer(("0.0.0.0", 0), Backend) as free:
        first_port = free.server_port
    ports = [first_port + 10 * gpu for gpu in range(3)]
    servers = [http.server.ThreadingHTTPServer(("0.0.0.0", port), Backend) for port in ports]
    for server in servers:
        server.delay_s, server.status, server.health, server.busy, server.answers = 0, 200, 200, False, []
        threading.Thread(target=server.serve_forever, daemon=True).start()
    yield servers
    for server in servers:
        server.shutdown()


@pytest.fixture
def traefik(tmp_path):
    routes = tmp_path / "routes"
    routes.mkdir()
    mounts = ["-v", f"{STATIC}:/etc/traefik/traefik.yaml:ro", "-v", f"{routes}:/etc/traefik/routes:ro"]
    publish = ["-p", "127.0.0.1::80", "-p", "127.0.0.1::8080"]
    host = "--add-host=host.docker.internal:host-gateway"  # Docker on Linux does not know this name by itself
    started = _docker("run", "-d", "--rm", *publish, host, *mounts, IMAGE)
    assert started.returncode == 0, started.stderr
    container = started.stdout.strip()
    ports = [_docker("port", container, port).stdout.strip().rsplit(":", 1)[1] for port in ("80", "8080")]
    yield routes, *(f"http://127.0.0.1:{port}" for port in ports)
    _docker("stop", "-t", "1", container)


def state(api):
    return traefik_state(http_get, api) or {}  # nothing while it starts


def post(url, host, path="/v1/completions", body=b"{}"):
    request = urllib.request.Request(url + path, body, {"Host": host, "Authorization": "Bearer client"})
    try:
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.status, json.load(answer)
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers)


def wait_for(check, seconds=15):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "Traefik did not take the change"
        time.sleep(0.2)


def url_of(server):
    return f"http://host.docker.internal:{server.server_port}"


@pytest.fixture
def router(traefik, backends, company, deployments, tmp_path):
    """The first two backends are two sleep groups, the third one is a copy of its own.
    `small` sleeps only, `alone` has no sleeping copy, `both` has both."""
    routes, web, api = traefik
    company = replace(
        company,
        machines={"one": Machine("host.docker.internal", "A100-80GB", 3, dedicated_gpus=(2,))},
        first_port=backends[0].server_port,
        router=replace(company.router, domain="models.test", max_body_mb=32),
        sleep_groups={"one": SleepGroup("one", 0, 96), "two": SleepGroup("one", 1, 96)},
    )
    record = replace(deployments["chat-small"], name="small", copies=None, sleep_groups=("one", "two"))
    record = replace(record, capacity=Capacity(10, 2))
    records = {
        "small": record,
        "alone": replace(record, name="alone", tier="dedicated", copies=1, sleep_groups=()),
        "both": replace(record, name="both", tier="dedicated", copies=1),
    }
    keys = {name: f"sk-{name}" for name in ("small", "both")}
    files = machine_files(company, records, keys)["router-1.internal"]
    (tmp_path / "machine.json").write_text(files.pop("machine.json"))
    for file, content in files.items():
        (tmp_path / file).write_text(content)
    wait_for(lambda: healthy_urls(state(api)) == {url_of(server) for server in backends[:2]})

    class Router:
        servers = backends

        def set_route(self, name, limit, *urls):
            """With the real tgs-machine."""
            env = os.environ | {
                "TGS_FOLDER": str(tmp_path),
                "SSH_ORIGINAL_COMMAND": " ".join(["route", name, str(limit), *urls]),
            }
            subprocess.run([SCRIPT], env=env, check=True, capture_output=True)
            route = wanted(company, records[name], urls, limit)
            wait_for(lambda: read(state(api)).get(name) == route)  # else the scaler would write it each minute
            wait_for(lambda: set(urls) <= healthy_urls(state(api)))

        def ask(self, name, path="/v1/completions", **options):
            return post(web, f"{name}.models.test", path, **options)

        def ask_at_once(self, name, count):
            with ThreadPoolExecutor(count) as pool:
                return sorted(code for code, _ in pool.map(lambda _: self.ask(name), range(count)))

        def announce(self, name, size):
            """The answer to a request that has not sent its body yet."""
            client = http.client.HTTPConnection(web.removeprefix("http://"), timeout=10)
            client.putrequest("POST", "/v1/completions", skip_host=True)
            client.putheader("Host", f"{name}.models.test")
            client.putheader("Content-Length", str(size))
            client.endheaders()
            return client.getresponse().status

        def memory_taken(self):
            """In bytes, since Traefik began."""
            with urllib.request.urlopen(f"{api}/metrics", timeout=10) as metrics:
                return float(re.search(r"^go_memstats_alloc_bytes_total (\S+)", metrics.read().decode(), re.M)[1])

    return Router()


def test_traefik_follows_the_route_and_answers_the_excess_with_429(router):
    one, _, own = router.servers
    router.set_route("alone", 2, url_of(own))
    assert router.ask("alone")[1]["copy"] == own.server_port
    assert router.ask("alone", "/sleep")[0] == 404  # vLLM's own calls are not reachable
    assert router.ask("other")[0] == 404
    own.delay_s = 1
    assert router.ask_at_once("alone", 6) == [200, 200, 429, 429, 429, 429]

    router.set_route("alone", 2, url_of(one))
    assert router.ask("alone")[1]["copy"] == one.server_port
    router.set_route("alone", 2)  # no copy is left
    assert router.ask("alone")[0] == 503


def test_a_failed_request_goes_to_another_copy(router):
    one, _, own = router.servers
    router.set_route("alone", 9, url_of(one), url_of(own))
    one.status, one.health = 502, 503  # requests fail at once, and Traefik's next health check notices it
    assert router.ask_at_once("alone", 6) == [200] * 6
    assert 502 in one.answers


def test_the_second_copy_answers_when_the_main_copy_cannot(router):
    main, second, _ = router.servers
    status, answer = router.ask("small")
    assert status == 200 and answer["copy"] == main.server_port
    assert answer["keys"] == ["sk-small", "Bearer client"]  # the client's own key is for vLLM
    for main.status in (500, 502, 503):
        status, answer = router.ask("small", body=b"x" * 900_000)
        assert status == 200 and answer["copy"] == second.server_port and answer["size"] == 900_000
    main.status = 400  # the request is wrong: no other copy is asked
    assert router.ask("small")[0] == 400
    main.status = second.status = 503
    status, headers = router.ask("small")
    assert status == 503 and headers["Retry-After"] == "5"

    second.status = 200
    main.shutdown()
    main.server_close()  # the group is lost
    assert router.ask("small")[1]["copy"] == second.server_port


def test_a_request_takes_the_memory_of_its_own_body_and_one_above_the_limit_is_refused(router):
    router.set_route("alone", 9, url_of(router.servers[2]))
    before = router.memory_taken()
    for name in ("alone", "small"):
        assert router.ask_at_once(name, 9) == [200] * 9
        assert router.announce(name, 32_000_001) == 413
    assert router.memory_taken() - before < 32_000_000  # less than one body at the limit


def test_only_the_main_copy_may_decline_because_it_is_busy(router):
    main, second, _ = router.servers
    main.busy = second.busy = True
    assert router.ask("small")[1]["copy"] == second.server_port
    second.status = 503
    assert router.ask("small")[1]["copy"] == main.server_port
    second.status = 429  # the request has waited for its whole limit
    main.answers.clear()
    assert router.ask("small")[0] == 429 and main.answers == [503]


def test_a_copy_whose_health_check_fails_is_not_asked(router):
    main, second, _ = router.servers
    main.health = 503
    wait_for(lambda: router.ask("small")[1].get("copy") == second.server_port)
    main.answers.clear()
    assert router.ask("small")[0] == 200 and main.answers == []


def test_a_sleeping_copy_takes_what_the_copies_with_a_gpu_cannot(router):
    main, _, own = router.servers
    router.set_route("both", 1, url_of(own))
    assert router.ask("both")[1]["copy"] == own.server_port
    own.delay_s = 1
    assert router.ask_at_once("both", 3) == [200, 200, 200] and main.answers.count(200) == 2  # above the limit
    own.delay_s, own.status = 0, 503
    assert router.ask("both")[1]["copy"] == main.server_port
    router.set_route("both", 1)  # no copy is left
    assert router.ask("both")[1]["copy"] == main.server_port
