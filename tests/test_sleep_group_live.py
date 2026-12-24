"""A sleep group on the real llama-swap and the member program, with a pretend vLLM.

TGS_BIN is a folder with both programs; without it, these tests are skipped.
"""

import itertools
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from tiered_gpu_serving import sleepgroup
from tiered_gpu_serving.settings import SleepGroup, WarmUp
from tiered_gpu_serving.sleepgroup import write_group

BIN = os.environ.get("TGS_BIN")
pytestmark = [pytest.mark.integration, pytest.mark.skipif(BIN is None, reason="set TGS_BIN to run")]

CAP_GB = 35  # three members, 80 GB GPU: the pool is 74 GB, so two are awake at most
MEMBERS = ("member-a", "member-b", "member-c")


class Group:
    def __init__(self, folder: Path, url: str, keys: dict[str, str]):
        self.folder, self.url, self.keys = folder, url, keys

    def ask(self, member: str, key_of: str | None = None, path: str = "/v1/completions", hold_s: float = 0) -> int:
        body = json.dumps({"model": member, "prompt": "x", "hold_s": hold_s}).encode()
        headers = {"Authorization": f"Bearer {self.keys[key_of or member]}", "Content-Type": "application/json"}
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + path, body, headers), timeout=40) as answer:
                return answer.status
        except urllib.error.HTTPError as error:
            return error.code

    def events(self, member: str | None = None) -> list[dict]:
        log = self.folder / "events.log"
        lines = log.read_text().splitlines() if log.exists() else []
        return [e for e in map(json.loads, lines) if member in (None, e["member"])]

    def names(self, member: str) -> list[str]:
        return [e["event"] for e in self.events(member)]

    def most_awake(self) -> int:
        awake, most = set(), 0
        for e in self.events():
            if e["event"] in ("started", "awake"):
                awake.add(e["member"])
            elif e["event"] in ("asleep", "killed"):
                awake.discard(e["member"])
            most = max(most, len(awake))
        return most

    def fail(self, member: str, how: str) -> Path:
        file = self.folder / f"{member}.{how}"
        file.touch()
        return file


def free_ports(count: int) -> int:
    """The first of `count` free ports in a row, so that these tests can run side by side."""
    while True:
        first = random.randrange(20_000, 40_000)
        sockets = [socket.socket() for _ in range(count)]
        try:
            for i, s in enumerate(sockets):
                s.bind(("127.0.0.1", first + i))
            return first
        except OSError:
            continue
        finally:
            for s in sockets:
                s.close()


@pytest.fixture
def group(company, deployments, tmp_path, monkeypatch):
    first = free_ports(2 + 5 * len(MEMBERS))  # llama-swap, the metrics page, the members, their `serve` per revision
    monkeypatch.setattr(sleepgroup, "FIRST_MEMBER_PORT", first + 2)
    base = replace(deployments["chat-small"], warm_up=WarmUp("/v1/completions", {"prompt": "x"}))
    records = {name: replace(base, name=name) for name in MEMBERS}
    machine = tmp_path / "live" / "machine"

    revisions = itertools.count(1)

    def write(members, records=records, limit_s=3):
        caps = dict.fromkeys(members, float(CAP_GB))
        write_group(company, records, SleepGroup("live", "gpu-c", 3, 96.0, 8100, 8101, "unused", caps), tmp_path)
        revision = next(revisions)
        text = (machine / "llama-swap.yaml").read_text().replace("/etc/llama-swap", str(machine))
        text = text.replace("2REVISION00", str(first + 2 + revision * len(MEMBERS)))
        text = text.replace("REVISION", str(revision))  # as start.py does
        text = text.replace(sleepgroup.PID_DIR, str(tmp_path))
        text = text.replace("--limit 30s", f"--limit {limit_s}s")
        text = text.replace(sleepgroup.CONTAINER_LOG, str(tmp_path / "vllm.log"))
        (tmp_path / "llama-swap.yaml").write_text(text)

    write(MEMBERS)
    keys = {r["model"]: r["key"] for r in json.loads((machine / "warm-up.json").read_text())}
    programs = tmp_path / "bin"
    programs.mkdir()
    shutil.copy(Path(__file__).parents[1] / "lab/vllm", programs / "vllm")
    env = os.environ | {
        "PATH": f"{programs}:{BIN}:{os.environ['PATH']}",
        "FAKE_VLLM_DIR": str(tmp_path),
        "VLLM_SERVER_DEV_MODE": "1",
    }
    ports = [str(first + 2 + i) for i in range(len(MEMBERS))]
    commands = [
        ["llama-swap", "-config", tmp_path / "llama-swap.yaml", "-listen", f"127.0.0.1:{first}", "-watch-config"],
        ["member", "metrics", "-listen", f"127.0.0.1:{first + 1}", *ports],
    ]
    with open(tmp_path / "llama-swap.log", "w") as log:
        servers = [subprocess.Popen(command, env=env, stdout=log, stderr=log) for command in commands]
    running = Group(tmp_path, f"http://127.0.0.1:{first}", keys)
    running.write, running.records, running.metrics_url = write, records, f"http://127.0.0.1:{first + 1}/metrics"
    for _ in range(50):
        try:
            urllib.request.urlopen(f"{running.url}/health", timeout=1).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        pytest.fail((tmp_path / "llama-swap.log").read_text())
    yield running
    for server in servers:
        server.kill()
        server.wait()
    for pid in {e["pid"] for e in running.events()}:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_members_take_turns_within_the_gpu_and_wake_instead_of_starting_again(group):
    assert [group.ask(m) for m in MEMBERS] == [200] * 3
    began = time.monotonic()
    assert [group.ask(m) for m in ("member-a", "member-b")] == [200] * 2
    assert time.monotonic() - began < 6  # each puts another member to sleep first, without llama-swap's 10 s wait
    assert group.most_awake() == 2
    assert all(group.names(m).count("started") == 1 for m in MEMBERS)
    assert not any("request-while-asleep" in group.names(m) for m in MEMBERS)


def test_a_burst_waits_in_vllm_and_gets_no_429(group):
    answers = []
    burst = [threading.Thread(target=lambda: answers.append(group.ask("member-a", hold_s=1))) for _ in range(40)]
    for request in burst:
        request.start()
    for request in burst:
        request.join()
    assert answers == [200] * 40


def test_a_member_with_a_request_in_progress_is_never_put_to_sleep(group):
    results = []
    holders = [threading.Thread(target=lambda m=m: results.append(group.ask(m, hold_s=2))) for m in MEMBERS[:2]]
    for thread in holders:
        thread.start()
    while not all("request" in group.names(m) for m in MEMBERS[:2]):
        assert not results, "a request ended before it reached its member"
        time.sleep(0.05)
    assert group.ask("member-c") == 200
    for thread in holders:
        thread.join()
    assert results == [200, 200]
    for member in MEMBERS[:2]:
        names = group.names(member)
        assert "asleep" not in names or names.index("answer") < names.index("asleep")
    assert group.most_awake() == 2


def test_a_killed_server_starts_again_on_a_later_request(group):
    group.ask("member-a")
    engine = int((group.folder / "member-a.engine").read_text())
    os.kill(group.events("member-a")[0]["pid"], signal.SIGKILL)
    time.sleep(3)
    with pytest.raises(ProcessLookupError):  # nothing is left that would hold GPU memory
        os.kill(engine, 0)
    assert group.ask("member-a") == 200
    assert group.names("member-a").count("started") == 2


def test_a_failed_wake_gives_an_error_and_the_next_request_recovers(group):
    for member in MEMBERS:
        group.ask(member)
    sleeper = next(m for m in MEMBERS if group.names(m)[-1] == "asleep")
    fault = group.fail(sleeper, "fail_wake")
    assert group.ask(sleeper) >= 500
    with pytest.raises(ProcessLookupError):  # stopped, so that it holds no GPU memory
        os.kill(group.events(sleeper)[0]["pid"], 0)
    fault.unlink()
    assert group.ask(sleeper) == 200
    assert "request-while-asleep" not in group.names(sleeper)


def test_a_member_that_hangs_on_sleep_is_stopped_so_that_the_next_one_gets_its_memory(group):
    group.ask("member-a")
    group.ask("member-b")
    for member in MEMBERS[:2]:
        group.fail(member, "hang_sleep")
    assert group.ask("member-c") == 200
    alive = []
    for member in MEMBERS[:2]:
        try:
            os.kill(group.events(member)[0]["pid"], 0)
            alive.append(member)
        except ProcessLookupError:
            pass
    assert len(alive) == 1


def test_a_key_opens_only_its_own_member_and_no_operator_calls(group):
    assert group.ask("member-b", key_of="member-a") in (401, 403, 404)
    assert group.ask("member-a", path="/api/models/unload") in (401, 403, 404)
    assert group.events() == []


def test_the_metrics_page_has_every_member_that_was_started_asleep_or_not(group):
    for member in MEMBERS:
        group.ask(member)
    assert group.most_awake() == 2
    with urllib.request.urlopen(group.metrics_url, timeout=5) as page:
        lines = page.read().decode().splitlines()
    running = [line for line in lines if line.startswith("vllm:num_requests_running{")]
    assert running == [f'vllm:num_requests_running{{model_name="{member}"}} 0.0' for member in MEMBERS]


def reloaded(group, step: str = "configuration reloaded") -> None:
    log = group.folder / "llama-swap.log"
    deadline = time.monotonic() + 30
    while step not in log.read_text():
        assert time.monotonic() < deadline, log.read_text()
        time.sleep(0.05)


def test_one_member_leaves_and_one_joins_without_a_restart_of_the_others(group):
    group.write(MEMBERS[:2])
    reloaded(group)
    assert [group.ask("member-a"), group.ask("member-b")] == [200, 200]
    (group.folder / "llama-swap.log").write_text("")
    group.write(MEMBERS[1:])
    reloaded(group)
    group.keys = {**group.keys, **new_keys(group)}
    assert [group.ask("member-b"), group.ask("member-c")] == [200, 200]
    assert [group.names(member).count("started") for member in MEMBERS] == [1, 1, 1]


def test_requests_before_and_during_a_change_of_the_group_are_answered(group):
    for member in ("member-b", "member-c", "member-a"):
        group.ask(member)
    answers = []
    requests = [
        threading.Thread(target=lambda m=m: answers.append(group.ask(m, hold_s=2))) for m in ("member-a", "member-c")
    ]
    seen = len(group.events())
    for request in requests:
        request.start()
    while [e["event"] for e in group.events()[seen:]].count("request") < 2:
        time.sleep(0.02)
    group.write(MEMBERS, group.records | {"member-b": replace(group.records["member-b"], model="org/new-version")})
    reloaded(group, "reloading configuration")
    time.sleep(0.3)
    # The new llama-swap wants to start member-b, while the old one still waits for the first two requests.
    requests += [threading.Thread(target=lambda m=m: answers.append(group.ask(m))) for m in reversed(MEMBERS)]
    for request in requests[2:]:
        request.start()
    for request in requests:
        request.join()
    assert answers == [200] * 5
    assert group.most_awake() == 2


def test_a_change_waits_for_a_member_that_goes_to_sleep_late(group):
    """llama-swap gives a stop 30 s when it reloads. Then it kills `serve`, and `member sleep` goes on alone."""
    group.write(MEMBERS, limit_s=30)
    reloaded(group)
    for member in ("member-b", "member-c", "member-a"):
        group.ask(member)
    long_answer = threading.Thread(target=group.ask, args=("member-a",), kwargs={"hold_s": 40})
    long_answer.start()
    time.sleep(0.5)
    group.write(MEMBERS, group.records | {"member-b": replace(group.records["member-b"], model="org/new-version")})
    time.sleep(3)
    others = [threading.Thread(target=group.ask, args=(member,)) for member in ("member-b", "member-c")]
    for request in others:
        request.start()
    for request in [*others, long_answer]:
        request.join()
    assert group.names("member-b").count("started") == 2
    assert group.most_awake() == 2


def new_keys(group) -> dict[str, str]:
    requests = json.loads((group.folder / "live" / "machine" / "warm-up.json").read_text())
    return {request["model"]: request["key"] for request in requests}


def test_a_member_with_a_new_version_starts_again_and_the_others_do_not(group):
    group.ask("member-a")
    group.ask("member-b")
    group.write(MEMBERS, group.records | {"member-a": replace(group.records["member-a"], model="org/new-version")})
    reloaded(group)
    assert [group.ask("member-a"), group.ask("member-b")] == [200, 200]
    assert [group.names(member).count("started") for member in ("member-a", "member-b")] == [2, 1]
