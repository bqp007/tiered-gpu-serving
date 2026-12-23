"""A sleep group on the real llama-swap and the patched vllm-wrapper, with a pretend vLLM.

TGS_BIN is a folder with both programs; without it, these tests are skipped.
"""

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

CAP_GB = 35  # three members, 80 GB GPU: the pool is 77 GB, so two are awake at most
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
    first = free_ports(1 + 2 * len(MEMBERS))  # llama-swap, the members, their wrappers
    monkeypatch.setattr(sleepgroup, "FIRST_MEMBER_PORT", first + 1)
    base = replace(deployments["chat-small"], warm_up=WarmUp("/v1/completions", {"prompt": "x"}))
    records = {name: replace(base, name=name) for name in MEMBERS}
    settings = SleepGroup("live", "gpu-c", 3, 96.0, 8100, "unused", dict.fromkeys(MEMBERS, float(CAP_GB)))
    write_group(company, records, settings, tmp_path)
    machine = tmp_path / "live" / "machine"
    config = machine / "llama-swap.yaml"
    text = config.read_text().replace("/etc/llama-swap", str(machine))
    text = text.replace("--pid-file /tmp", f"--pid-file {tmp_path}")
    text = text.replace("--sleep-timeout 30s", "--sleep-timeout 2s")
    text = text.replace(sleepgroup.CONTAINER_LOG, str(tmp_path / "vllm.log"))
    config.write_text(f"startPort: {first + 1 + len(MEMBERS)}\n{text}")
    keys = {r["model"]: r["key"] for r in json.loads((machine / "warm-up.json").read_text())}

    programs = tmp_path / "bin"
    programs.mkdir()
    shutil.copy(Path(__file__).parent / "fake_vllm.py", programs / "vllm")
    address = f"127.0.0.1:{first}"
    env = os.environ | {
        "PATH": f"{programs}:{BIN}:{os.environ['PATH']}",
        "FAKE_VLLM_DIR": str(tmp_path),
        "VLLM_SERVER_DEV_MODE": "1",
    }
    with open(tmp_path / "llama-swap.log", "w") as log:
        command = ["llama-swap", "-config", config, "-listen", address]
        server = subprocess.Popen(command, env=env, stdout=log, stderr=log)
    running = Group(tmp_path, f"http://{address}", keys)
    for _ in range(50):
        try:
            urllib.request.urlopen(f"{running.url}/health", timeout=1).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        pytest.fail((tmp_path / "llama-swap.log").read_text())
    yield running
    server.kill()
    server.wait()
    for pid in {e["pid"] for e in running.events()}:
        try:
            os.kill(pid, signal.SIGKILL)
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


def test_a_member_with_a_request_in_progress_is_never_put_to_sleep(group):
    results = []
    holders = [threading.Thread(target=lambda m=m: results.append(group.ask(m, hold_s=2))) for m in MEMBERS[:2]]
    for thread in holders:
        thread.start()
    while not all("request" in group.names(m) for m in MEMBERS[:2]):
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
    os.kill(group.events("member-a")[0]["pid"], signal.SIGKILL)
    time.sleep(3)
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
