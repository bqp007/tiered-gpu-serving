"""tgs-gpu with the settings that `tgs files` writes and a pretend vLLM. Needs Go."""

import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tgs.commands.files import copy_compose_file, machine_files
from tgs.settings import SleepGroup, WarmUp

ROOT = Path(__file__).parents[2]
pytestmark = [pytest.mark.integration, pytest.mark.skipif(shutil.which("go") is None, reason="needs Go")]

A, B, C = MEMBERS = ("member-a", "member-b", "member-c")
D = "member-d"  # joins in some tests
MEMBER_GB = 35  # three members, 80 GB GPU: the room is 74 GB, so two are awake at most


@pytest.fixture(scope="session")
def program(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("bin") / "tgs-gpu"
    subprocess.run(["go", "build", "-race", "-o", path, "."], cwd=ROOT / "gpu-proxy", check=True)
    shutil.copy(ROOT / "simulation/vllm", path.parent)
    return path


class Group:
    """One running group. Its members answer to their name."""

    def __init__(self, program: Path, folder: Path, company, record, wait_s: float = 5, start_s=60, **env: str):
        self.folder, self.company, self.record, self.wait_s = folder, company, record, wait_s
        scaler = replace(company.scaler, start_timeout_minutes=start_s / 60)
        groups = {"live": SleepGroup("gpu-c", 3, 96), "other": SleepGroup("gpu-d", 0, 96)}  # only "live" runs
        self.company = replace(company, sleep_groups=groups, scaler=scaler)
        self.write(MEMBERS)
        self.run(program, **env)

    def run(self, program: Path, **env: str) -> None:
        self.port = _free_port()
        files = ["-settings", self.folder / "tgs-gpu.json", "-keys", self.folder / "keys.json"]
        command = [program, *files, "-listen", f"127.0.0.1:{self.port}"]
        env |= {
            "FAKE_VLLM_DIR": str(self.folder),
            "VLLM_SERVER_DEV_MODE": "1",
            "PATH": f"{program.parent}:{os.environ['PATH']}",
            "GORACE": "atexit_sleep_ms=0",  # else it lives 1 s after it stopped its servers, and starts them again
        }
        with open(self.folder / "log", "w") as log:
            self.process = subprocess.Popen(command, env=os.environ | env, stdout=log, stderr=log)

    def write(self, members, **changes) -> None:
        """The settings, with `changes` in the record of some members. `members` may give their memory."""
        sizes = members if isinstance(members, dict) else dict.fromkeys(members, MEMBER_GB)
        records = {
            name: replace(self.record, name=name, awake_memory_gb=gb, accepted_wait_s=self.wait_s)
            for name, gb in sizes.items()
        }
        records |= {n: replace(d, **changes[n[-1]]) for n, d in records.items() if n[-1] in changes}
        files = machine_files(self.company, records, {name: [f"sk-{name}"] for name in sizes})["gpu-c.internal"]
        (self.folder / "keys.json").write_text(files["keys/keys.json"])
        (self.folder / "tgs-gpu.json").write_text(files["sleep-groups/live/tgs-gpu.json"])

    def make_room_for_one(self) -> None:
        self.company = replace(self.company, placement=replace(self.company.placement, sleeping_memory_gb=14))
        self.write(MEMBERS)  # 80 - 3 x 14 = 38 GB
        time.sleep(2.5)

    def ready(self, member: str, if_free=False) -> bool:
        """Without a member: the whole program."""
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/health/{member}".rstrip("/"))
        if if_free:
            request.add_header("X-Tgs-If-Free", "yes")
        try:
            return urllib.request.urlopen(request, timeout=2).status == 200
        except OSError:
            return False

    def wait_ready(self, *members: str) -> "Group":
        self.wait(lambda: all(map(self.ready, members or MEMBERS)))
        return self

    def wait(self, condition, seconds: float = 20) -> None:
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, (self.folder / "log").read_text()
            time.sleep(0.05)

    def ask(
        self, member: str, hold_s: float = 0, key: str | None = None, path="/v1/completions", if_free=False, **body
    ) -> int:
        data = json.dumps({"model": member, "prompt": "x", "hold_s": hold_s} | body).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data)
        request.add_header("Authorization", f"Bearer {key or f'sk-{member}'}")
        if if_free:
            request.add_header("X-Tgs-If-Free", "yes")
        try:
            with urllib.request.urlopen(request, timeout=40) as answer:
                answer.read()
                return answer.status
        except urllib.error.HTTPError as error:
            return error.code

    def timed(self, member: str, **options) -> tuple[int, float]:
        began = time.monotonic()
        return self.ask(member, **options), time.monotonic() - began

    def events(self, member: str | None = None) -> list[dict]:
        lines = (self.folder / "events.log").read_text().splitlines()
        return [e for e in map(json.loads, lines) if member in (None, e["member"])]

    def names(self, member: str) -> list[str]:
        return [e["event"] for e in self.events(member)]

    def metrics(self) -> list[str]:
        return urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics").read().decode().splitlines()

    def kill(self, member: str) -> None:
        os.kill([e["pid"] for e in self.events(member) if e["event"] == "started"][-1], signal.SIGKILL)

    def most_awake(self) -> int:
        awake, most = set(), 0
        for e in self.events():
            if e["event"] in ("started", "awake"):
                awake.add(e["member"])
            elif e["event"] == "asleep":
                awake.discard(e["member"])
            most = max(most, len(awake))
        return most

    def stop(self) -> None:
        self.process.send_signal(signal.SIGTERM)
        self.process.wait(40)
        log = (self.folder / "log").read_text()
        assert "DATA RACE" not in log and "panic" not in log, log


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def start(program, company, deployments, tmp_path):
    record = replace(
        deployments["chat-small"],
        tier="sleep_group",
        copies=None,
        sleep_groups=("live",),
        warm_up=WarmUp("/v1/completions", {"prompt": "x"}),
    )
    groups = []

    def start(**options) -> Group:
        groups.append(Group(program, tmp_path, company, record, **options))
        return groups[-1]

    yield start
    for group in groups:
        group.stop()


@pytest.fixture
def group(start) -> Group:
    return start().wait_ready()


@pytest.fixture
def background():
    with ThreadPoolExecutor(64) as pool:
        yield pool.submit


def test_members_take_turns_within_the_memory(group):
    for _ in range(3):
        assert [group.ask(m) for m in MEMBERS] == [200] * 3
    assert group.most_awake() == 2
    assert not any("request-while-asleep" in group.names(m) for m in MEMBERS)
    assert all(group.names(m).count("started") == 1 for m in MEMBERS)


def test_the_main_copies_wake_again_when_a_second_copy_is_quiet(start):
    group = start(FAKE_SLEEP_S="1").wait_ready()
    group.wait(lambda: "awake" in group.names(A) and "awake" in group.names(B))  # they fit, so no request waits
    group.write(MEMBERS, c={"sleep_groups": ("other", "live")})
    time.sleep(2.5)
    assert [group.ask(m) for m in (A, B, C)] == [200] * 3 and group.names(A)[-1] == "asleep"
    asked = time.time()
    group.wait(lambda: group.names(A)[-1] == "awake")
    assert time.time() - asked > 15 and group.names(C)[-1] == "asleep" and group.most_awake() == 2
    status, took = group.timed(A)
    assert status == 200 and took < 0.5


def test_a_second_copy_that_woke_too_late_for_its_request_is_awake_for_the_next_one(start):
    group = start(wait_s=1, FAKE_SLEEP_S="0.8").wait_ready()
    group.write(MEMBERS, c={"sleep_groups": ("other", "live")})
    group.wait(lambda: "awake" in group.names(A) and "awake" in group.names(B))
    time.sleep(2.5)
    assert group.ask(C) == 429  # a sleep and a wake take 1.6 s
    time.sleep(3)
    status, took = group.timed(C)
    assert status == 200 and took < 0.3


def test_a_busy_member_pauses_for_another_ones_turn_and_goes_on(group, background):
    held = [background(group.timed, m, hold_s=2) for m in (A, B)]
    time.sleep(0.5)
    status, took = group.timed(C)
    assert status == 200 and took < 1
    assert [status for status, _ in (h.result() for h in held)] == [200, 200] and group.most_awake() == 2
    # Whole answers, and none begun twice: one request each, and one of the warm-up.
    assert [group.names(m).count("request") for m in (A, B)] == [2, 2]


def test_the_first_choice_passes_a_request_on_when_a_busy_member_would_pause(group, background):
    group.ask(A)
    assert group.ask(C, if_free=True) == 200  # B or A sleeps
    held = [background(group.ask, m, 2) for m in (A, C)]
    time.sleep(0.5)
    status, took = group.timed(B, if_free=True)
    assert status == 503 and took < 0.2
    assert [h.result() for h in held] == [200, 200] and "asleep awake asleep" not in " ".join(group.names(C))


def test_the_first_choice_passes_a_request_on_while_its_model_goes_to_sleep(start, background):
    group = start(FAKE_SLEEP_S="1").wait_ready()
    group.ask(A)
    group.ask(B)
    other = background(group.ask, C)  # A sleeps
    time.sleep(0.3)
    status, took = group.timed(A, if_free=True)
    assert status == 503 and took < 0.2 and other.result() == 200


def test_a_request_is_passed_on_while_a_load_waits_for_a_busy_member(group, background):
    group.write((*MEMBERS, D))  # two are awake at most
    group.wait_ready(*MEMBERS, D)
    held = [background(group.ask, m, 66, stream=True) for m in (A, B)]
    time.sleep(0.5)
    group.kill(C)
    group.wait(lambda: not (group.ready(A) and group.ready(B)), 65)  # after a minute, one of them must let C in
    for first_choice in (True, False):
        status, took = group.timed(D, if_free=first_choice)
        assert status == 503 and took < 0.2 and not group.ready(D)
    assert [h.result() for h in held] == [200, 200]
    assert group.wait_ready(C).ask(C) == 200


def test_a_request_without_room_is_refused_after_its_whole_wait(start, background):
    group = start(wait_s=1, FAKE_SLEEP_S="0.4").wait_ready()
    group.make_room_for_one()
    group.ask(A)
    (group.folder / f"{B}.hang_sleep").touch()
    held = background(group.ask, B, 0.1)  # its sleep hangs for 10 s and holds the room
    time.sleep(1)
    background(group.ask, A)
    time.sleep(1)
    status, took = group.timed(C)
    assert status == 429 and 0.9 < took < 1.4 and held.result() == 200


def test_a_stream_is_refused_when_it_has_not_begun_at_the_end_of_its_wait_and_goes_on_when_it_has(start):
    group = start(wait_s=2).wait_ready()
    group.write(MEMBERS, a={"serving_flags": ("--max-num-seqs", "1")})  # its vLLM runs one request, the others wait
    group.wait(lambda: group.names(A).count("started") == 2)
    assert group.wait_ready(A).ask(A) == 200  # awake
    connection = http.client.HTTPConnection("127.0.0.1", group.port)
    body = json.dumps({"model": A, "stream": True, "hold_s": 6})
    connection.request("POST", "/v1/completions", body, {"Authorization": f"Bearer sk-{A}"})
    begun = connection.getresponse()  # with its first part: it runs for 6 s, three times its wait
    status, took = group.timed(A, stream=True)  # waits inside vLLM for the first one
    assert status == 429 and took >= 2
    assert f'tgs_gpu_refused_total{{model_name="{A}"}} 1' in group.metrics()
    assert begun.status == 200 and begun.read().count(b"data: ") == 21  # all 20 parts, and the end


def test_a_frozen_server_keeps_a_stream_whose_wait_is_over_so_that_the_router_asks_the_other_copy(start):
    group = start(wait_s=3).wait_ready()
    assert group.ask(A) == 200  # awake
    (group.folder / f"{A}.frozen").touch()
    assert group.ask(A, stream=True) == 502  # after 4 s without progress, and not 429 after 3 s


def test_three_busy_members_share_the_gpu_and_every_answer_ends(start, background):
    """Each answer needs 2 s of the GPU, and vLLM computes its context again after each pause."""
    group = start(FAKE_SLEEP_S="0.1", FAKE_RESUME_S="0.4").wait_ready()
    group.make_room_for_one()
    began = time.monotonic()
    held = [background(group.ask, m, 2, stream=i % 2 == 0) for i, m in enumerate(MEMBERS * 2)]
    assert [h.result() for h in held] == [200] * 6
    # 6 s of work, as much again for the changes, and the time to see that answers go on:
    assert time.monotonic() - began < 20


def test_steady_traffic_for_two_members_does_not_shut_out_the_third(group, background):
    held = []
    for i in range(30):  # each member always has requests in progress
        held += [background(group.ask, m, 1) for m in (A, B)]
        time.sleep(0.3)
        if i == 5:
            third = background(group.timed, C)
    status, took = third.result()
    assert status == 200 and took < 1
    assert all(h.result() == 200 for h in held)


def test_a_crash_is_refused_at_once_and_repairs_itself(group, background):
    held = background(group.ask, A, 20)
    time.sleep(0.5)
    engine = int((group.folder / f"{A}.engine").read_text())
    group.kill(A)
    killed = time.monotonic()
    assert held.result() == 502 and time.monotonic() - killed < 0.5
    group.wait(lambda: not group.ready(A))
    status, took = group.timed(A)
    assert status == 503 and took < 0.2
    with pytest.raises(ProcessLookupError):  # it would hold the GPU memory
        os.kill(engine, 0)
    assert group.wait_ready(A).ask(A) == 200
    assert f"{A}: server ended: " in (group.folder / "log").read_text()


def test_a_stream_whose_engine_dies_before_the_first_part_gets_502(group, background):
    fault = group.folder / f"{A}.frozen"
    fault.touch()
    held = background(group.ask, A, stream=True)
    time.sleep(0.5)
    os.kill(int((group.folder / f"{A}.engine").read_text()), signal.SIGKILL)
    assert held.result() == 502
    fault.unlink()


def test_a_frozen_server_gives_up_its_waiting_requests_and_goes_on_when_it_recovers(group, background):
    begun = background(group.ask, A, 8, stream=True)
    time.sleep(0.5)
    fault = group.folder / f"{A}.frozen"
    fault.touch()
    status, took = group.timed(A, stream=True)  # vLLM has sent its 200 already: the router must see 502
    assert status == 502 and 3 < took < 7
    status, took = group.timed(A)
    assert status == 503 and took < 0.2 and not group.ready(A)
    fault.unlink()
    assert group.wait_ready(A).ask(A) == 200 and group.names(A).count("started") == 1
    assert begun.result() == 200


def test_a_server_that_stays_frozen_is_replaced(group):
    fault = group.folder / f"{A}.frozen"
    fault.touch()
    assert group.ask(A) == 502
    group.wait(lambda: group.names(A).count("started") == 2)
    fault.unlink()
    assert group.wait_ready(A).ask(A) == 200


def test_a_frozen_server_ends_at_once_when_another_model_needs_its_room(group, background):
    group.make_room_for_one()
    begun = background(group.ask, A, 20, stream=True)
    time.sleep(0.5)
    (group.folder / f"{A}.frozen").touch()
    assert group.ask(B) == 200  # A pauses for it, and then holds the room without progress
    time.sleep(1)
    status, took = group.timed(B)
    assert status == 200 and took < 5
    with pytest.raises(http.client.IncompleteRead):
        begun.result()


def test_a_long_answer_is_not_taken_for_frozen(group):
    assert group.ask(A, hold_s=16) == 200


def test_a_slow_client_is_not_taken_for_a_frozen_server(group):
    body = json.dumps({"model": A}).encode()
    connection = http.client.HTTPConnection("127.0.0.1", group.port)
    connection.putrequest("POST", "/v1/completions")
    connection.putheader("Authorization", f"Bearer sk-{A}")
    connection.putheader("Content-Length", str(len(body)))
    connection.endheaders(body[:5])
    time.sleep(13)
    connection.send(body[5:])
    assert connection.getresponse().status == 200 and group.names(A).count("started") == 1


def test_a_failed_wake_holds_no_memory(group):
    fault = group.folder / f"{C}.fail_wake"
    fault.touch()
    assert group.ask(C) == 503
    fault.unlink()
    assert group.wait_ready(C).ask(C) == 200 and group.most_awake() <= 2


def test_a_main_copy_whose_wake_fails_loads_less_and_less_often_and_leaves_the_others_alone(start):
    group = start()
    (group.folder / f"{A}.fail_wake").touch()  # before it wakes without a request
    group.wait_ready(B, C)
    time.sleep(10)
    assert group.names(A).count("started") <= 4  # after 1, 2, 4 and 8 s
    assert all(group.names(m).count("awake") <= 1 for m in (B, C))


def test_a_hanging_sleep_holds_no_memory(start):
    group = start(wait_s=20).wait_ready()
    group.ask(A)
    group.ask(B)
    (group.folder / f"{A}.hang_sleep").touch()
    status, took = group.timed(C)
    assert status == 200 and 9 < took < 12


def test_a_sleep_that_vllm_misreads_costs_no_restart(group):
    """vLLM reports a sleep as failed when another member takes GPU memory at that moment."""
    group.ask(A)
    group.ask(B)
    (group.folder / f"{A}.misread_sleep").touch()
    assert [group.ask(C), group.ask(A)] == [200, 200] and group.names(A).count("started") == 1


def test_a_sleep_after_a_quiet_time_costs_no_restart(group):
    group.ask(A)
    group.ask(B)
    time.sleep(6)  # vLLM closes a connection that is idle for 5 s
    assert [group.ask(C), group.ask(A)] == [200, 200] and group.names(A).count("started") == 1


def test_members_load_side_by_side_as_far_as_they_fit(start):
    group = start(FAKE_START_S="3").wait_ready(A, B)
    assert group.ask(A) == 200 and not group.ready(C)  # A fits beside C, which loads
    assert f'tgs_gpu_state{{model_name="{C}",state="loading"}} 1' in group.metrics()  # the scaler reads this word
    group.wait_ready()
    started = [group.events(m)[0]["at"] for m in MEMBERS]
    assert abs(started[0] - started[1]) < 1 and started[2] - started[0] > 3
    group.make_room_for_one()
    group.kill(A)
    group.wait(lambda: f'tgs_gpu_state{{model_name="{A}",state="off"}} 1' in group.metrics())  # and this one
    group.wait(lambda: group.names(A).count("started") == 2)
    status, took = group.timed(B)
    assert status == 503 and took < 0.3 and not group.ready(B)


def test_a_server_that_does_not_come_up_in_time_is_started_again(start):
    group = start(start_s=2, FAKE_START_S="60")
    group.wait(lambda: "vLLM did not start" in (group.folder / "log").read_text())
    group.wait(lambda: (group.folder / "log").read_text().count("vLLM did not start") > len(MEMBERS))


@pytest.fixture
def own(start, program):
    """A copy with the GPU to itself, whose vLLM runs two requests at a time. It is the member `own`."""

    def own(**changes) -> Group:
        group = start()
        group.stop()
        record = replace(group.record, name="own", sleep_groups=(), serving_flags=("--max-num-seqs", "2"), **changes)
        content = yaml.safe_load(copy_compose_file(group.company, record))["configs"]["settings"]["content"]
        (group.folder / "tgs-gpu.json").write_text(content)
        (group.folder / "keys.json").write_text(json.dumps({"own": [hashlib.sha256(b"sk-own").hexdigest()]}))
        group.run(program)
        group.wait(lambda: group.ready(""))
        return group

    return own


def test_a_copy_with_the_gpu_to_itself_never_sleeps(own):
    group = own()
    assert group.ask("own", key="wrong") == 401 and group.ask("own") == 200
    assert group.names("own")[:4] == ["started", "request", "answer", "request"]  # the warm-up, then this one


def test_a_full_copy_refuses_a_request_at_once_when_it_would_wait_longer_than_the_team_accepts(own, background):
    group = own(accepted_wait_s=4)
    burst = [background(group.ask, "own", 0.5) for _ in range(8)]  # the last one waits for 1.5 s
    assert {request.result() for request in burst} == {200} and group.ready("", if_free=True)
    held, asks_another_first = [], False
    for _ in range(50):  # 10 come in a second, and 4 end
        held.append(background(group.timed, "own", hold_s=0.5))
        time.sleep(0.1)
        asks_another_first |= group.ready("") and not group.ready("", if_free=True)  # what the router sees
    answers = [request.result() for request in held]
    assert asks_another_first and {status for status, _ in answers} == {200, 429}
    assert max(took for status, took in answers if status == 429) < 0.5
    assert max(took for status, took in answers if status == 200) < 4 + 0.5 + 1  # its run, and a look each second
    group.wait(lambda: group.ask("own") == 200, 5)


def test_a_copy_with_the_gpu_to_itself_lets_a_stream_that_it_took_wait_for_its_place(own, background):
    group = own(accepted_wait_s=1)
    streams = [background(group.ask, "own", 3, stream=True) for _ in range(3)]  # the third one waits for 3 s
    assert [stream.result() for stream in streams] == [200] * 3


def test_a_key_opens_one_member_and_no_operator_calls(group):
    seen = len(group.events())
    assert group.ask(A, key="wrong") == 401
    assert group.ask(A, path="/sleep") == 404
    assert group.ask(A, key=f"sk-{B}") == 404  # B's vLLM does not serve A
    assert "asleep" not in [e["event"] for e in group.events()[seen:] if e["member"] == A]


def test_a_changed_key_works_without_a_restart(group):
    keys = json.loads((group.folder / "keys.json").read_text())
    keys[A] = [hashlib.sha256(b"a-new-key").hexdigest()]
    (group.folder / "keys.json").write_text(json.dumps(keys))
    group.wait(lambda: group.ask(A, key="a-new-key") == 200)
    assert group.ask(A) == 401 and group.names(A).count("started") == 1


def test_members_leave_change_and_join_while_the_others_go_on(group, background):
    held = background(group.ask, A, 5), background(group.ask, B, 5)
    time.sleep(0.3)
    group.write((B, C, D), b={"serving_flags": ("--max-model-len", "2048")})
    group.wait(lambda: not group.ready(A) and not group.ready(B))  # both have requests in progress
    group.wait_ready(B, C, D)
    assert [h.result() for h in held] == [200, 200]
    assert group.ask(A) == 401
    assert [group.ask(m) for m in (B, C, D)] == [200] * 3
    assert [group.names(m).count("started") for m in (*MEMBERS, D)] == [1, 2, 1, 1]
    log = (group.folder / "log").read_text()
    assert log.index(" ended: ") < log.rindex(f"{B}: ready")  # the old servers of A and B left no room before


def test_a_restart_gives_the_answers_of_each_member_its_own_limit(group, background):
    group.write(MEMBERS, a={"restart_limit_s": 2})
    time.sleep(2.5)
    cut, whole = background(group.timed, A, hold_s=20), background(group.ask, B, 5)
    time.sleep(0.5)
    group.process.send_signal(signal.SIGTERM)
    time.sleep(0.5)
    with pytest.raises(OSError):
        group.ask(C)
    status, took = cut.result()
    assert status == 502 and 2 < took < 3.5
    assert whole.result() == 200
    group.process.wait(3)  # with the last answer


def test_a_new_version_gives_the_answers_of_the_old_one_its_limit(group, background):
    group.write(MEMBERS, a={"restart_limit_s": 1})
    time.sleep(2.5)
    held = background(group.timed, A, hold_s=20)
    time.sleep(0.5)
    group.write(MEMBERS, a={"restart_limit_s": 1, "serving_flags": ("--max-model-len", "2048")})
    status, took = held.result()
    assert status == 502 and 1.4 < took < 5
    assert group.wait_ready(A).ask(A) == 200


def test_a_stream_arrives_part_by_part(group):
    connection = http.client.HTTPConnection("127.0.0.1", group.port)
    body = json.dumps({"model": A, "stream": True, "hold_s": 2})
    connection.request("POST", "/v1/completions", body, {"Authorization": f"Bearer sk-{A}"})
    answer, times = connection.getresponse(), []
    while answer.read1():
        times.append(time.monotonic())
    assert len(times) >= 20 and times[-1] - times[0] > 1.5


def test_clients_keep_the_model_name_that_they_send_today(group):
    assert group.ask(A, model=group.record.model) == 200


def test_the_metrics_page_has_the_group_and_all_its_servers(group):
    assert [group.ask(m) for m in MEMBERS] == [200] * 3
    group.kill(A)
    group.wait(lambda: not group.ready(A))
    group.wait_ready(A)
    page = group.metrics()
    for m in MEMBERS:
        assert f'tgs_gpu_wait_seconds_count{{model_name="{m}"}} 1' in page
        assert f'vllm:num_requests_running{{engine="0",model_name="{m}"}} 0.0' in page
    ended = [line for line in page if line.startswith("tgs_gpu_servers_ended_total")]
    assert ended == [f'tgs_gpu_servers_ended_total{{model_name="{m}"}} {int(m == A)}' for m in MEMBERS]
