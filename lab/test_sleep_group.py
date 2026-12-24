"""The sleep groups and the access rules, in the running lab. See lab/README.md."""

import json
import time
from collections import Counter

import pytest
from conftest import FOLDER, STATE

MEMBERS = ("search-rerank", "chat-small", "docs-writer")
GROUPS = {"gpu-c": "small-1", "gpu-d": "small-2"}
ACCEPTED_WAIT_S = 5  # of each one, in config/deployments.yaml
ONE_GPU_REFUSES = 0.01  # at most: all three members then share one GPU, on which two fit
SETTLE_S = 8  # the client's requests end, and Traefik's health checks come round


def ask(lab, member: str) -> int:
    path = "/v1/rerank" if member == "search-rerank" else "/v1/completions"
    return http(lab, "POST", f"http://10.77.0.100{path}", {"Host": f"{member}.models.lab"}, {"model": member})


def http(lab, method: str, url: str, headers: dict | None = None, body: dict | None = None) -> int:
    code = f"""
import json, urllib.error, urllib.request
body = json.dumps({body!r}).encode() if {body!r} else None
request = urllib.request.Request({url!r}, body, {headers or {}!r}, method={method!r})
try:
    print(urllib.request.urlopen(request, timeout=60).status)
except urllib.error.HTTPError as error:
    print(error.code)
"""
    return int(lab.python(code))


def ready(lab, *machines: str) -> bool:
    """All members of these groups can answer without a load from disk."""
    checks = [f"http://{machine}:9000/health/{member}" for machine in machines for member in MEMBERS]
    code = f"""
import urllib.request
try:
    print(all(urllib.request.urlopen(url, timeout=2).status == 200 for url in {checks!r}))
except OSError:
    print(False)
"""
    return lab.python(code).strip() == "True"


def kill_vllm(lab, machine: str, member: str) -> None:
    events = map(json.loads, (STATE / machine / "events.log").read_text().splitlines())
    pid = [e["pid"] for e in events if e["member"] == member and e["event"] == "started"][-1]
    lab.on(machine, "docker", "exec", f"tgs-{GROUPS[machine]}-tgs-gpu-1", "sh", "-c", f"kill -9 {pid}")


@pytest.fixture
def traffic(lab):
    """Light traffic for all members, from working groups. Gives the requests since a moment, once they have ended."""
    lab.wait("both groups are ready", lambda: ready(lab, "gpu-c", "gpu-d"))
    lab.traffic(search_rerank=0.5, chat_small=0.3, docs_writer=0.3)
    time.sleep(SETTLE_S)

    def since(moment: float) -> dict[str, list[dict]]:
        lab.traffic(search_rerank=0, chat_small=0, docs_writer=0)
        time.sleep(SETTLE_S)
        return {member: lab.requests(member, moment) for member in MEMBERS}

    yield since
    lab.traffic(search_rerank=0, chat_small=0, docs_writer=0)


def show(found: dict[str, list[dict]]) -> None:
    for member, rows in found.items():
        waits = [r["first_s"] for r in rows if r["status"] == 200]
        bad = [r["status"] for r in rows if r["status"] != 200]
        print(f"\n    {member}: {len(rows)} requests, longest wait {max(waits):.1f} s, not answered: {bad}", end="")


def answered_in_time(
    found: dict[str, list[dict]], limit_s: float = ACCEPTED_WAIT_S, cut: int = 0, refused_share: float = 0
) -> bool:
    """Every request got its answer, but for `cut` ones per member whose answer had begun, and this share of refusals:
    429 after the whole wait, or 503 where no copy is loaded."""
    show(found)
    for rows in found.values():
        status = Counter(r["status"] for r in rows)
        assert status.keys() <= {200, 429, 503, "cut"} and status[200] > 0
        assert status["cut"] <= cut and status[429] + status[503] <= refused_share * len(rows)
        assert max(r["first_s"] for r in rows if r["status"] != "cut") < limit_s + 1  # 1 s for the router
    return True


def test_members_that_do_not_fit_together_take_turns(lab, traffic):
    began = time.time()
    time.sleep(60)
    assert answered_in_time(traffic(began))


def test_on_crowded_gpus_busy_models_pause_so_that_nobody_is_refused(lab, traffic):
    lab.traffic(search_rerank=4, chat_small=4, docs_writer=4)  # each member always has requests in progress
    began = time.time()
    time.sleep(40)
    assert answered_in_time(traffic(began), refused_share=ONE_GPU_REFUSES)


def test_a_crashed_server_costs_one_wake(lab, traffic):
    began = time.time()
    for _ in range(3):
        kill_vllm(lab, "gpu-d", "docs-writer")
        time.sleep(15)
    assert answered_in_time(traffic(began), cut=6, refused_share=ONE_GPU_REFUSES)  # a server that loads holds its room


def test_a_frozen_server_is_found_and_the_second_copy_answers(lab, traffic):
    fault = STATE / "gpu-d/docs-writer.frozen"
    began = time.time()
    fault.touch()
    time.sleep(25)
    fault.unlink()
    assert answered_in_time(traffic(began), limit_s=7 + ACCEPTED_WAIT_S, refused_share=ONE_GPU_REFUSES)
    lab.wait("both groups are ready", lambda: ready(lab, "gpu-c", "gpu-d"))


@pytest.mark.parametrize("machine", ["gpu-c", "gpu-d"])
def test_a_machine_without_power_leaves_its_members_to_the_other_one(lab, traffic, machine):
    lab.traffic(search_rerank=3)  # the router always has a recent connection to each group
    lab.link(machine, "down")  # no answer and no refusal, also not on open connections
    lost = time.time()  # the requests before had reached it: they are lost with it
    time.sleep(30)
    found = traffic(lost)
    lab.link(machine, "up")
    assert answered_in_time(found, refused_share=ONE_GPU_REFUSES)


def test_during_an_update_of_a_group_the_other_one_answers(lab, traffic):
    began = time.time()
    file = f"{FOLDER}/sleep-groups/{GROUPS['gpu-c']}/compose.yaml"
    lab.on("gpu-c", "docker", "compose", "-f", file, "up", "-d", "--force-recreate")
    lab.wait("the updated group is ready", lambda: ready(lab, "gpu-c"))
    time.sleep(10)
    assert answered_in_time(traffic(began), refused_share=ONE_GPU_REFUSES)


def test_without_any_copy_the_answer_is_503_at_once(lab):
    lab.wait("both groups are ready", lambda: ready(lab, "gpu-c", "gpu-d"))
    for machine in ("gpu-c", "gpu-d"):
        kill_vllm(lab, machine, "docs-writer")
    began = time.time()
    assert ask(lab, "docs-writer") == 503 and time.time() - began < 3
    lab.wait("it has loaded from disk", lambda: ask(lab, "docs-writer") == 200)


def test_a_member_leaves_and_joins_while_the_others_go_on(lab, traffic):
    lab.traffic(chat_small=0)
    began = time.time()
    records = STATE / "config/deployments.yaml"
    before = records.read_text()
    first, member, *others = before.split("  - name: ")[1:]
    assert member.startswith("chat-small")
    rest = member[member.index("  - {") :]
    records.write_text(f"deployments:\n  - name: {first}{rest}")
    lab.copy_files()
    lab.wait("chat-small has left", lambda: ask(lab, "chat-small") == 404)
    time.sleep(5)
    records.write_text(before)
    for machine in GROUPS:  # one after the other: a load can take room that awake members need
        lab.copy_files(machine)
        lab.wait(f"it has loaded on {machine}", lambda m=machine: ready(lab, m))
    lab.copy_files("router-1", "router-2")
    lab.wait("chat-small answers again", lambda: ask(lab, "chat-small") == 200)
    found = traffic(began)
    del found["chat-small"]
    assert answered_in_time(found)


def test_only_the_api_of_the_models_is_reachable(lab):
    host = {"Host": "chat-small.models.lab"}
    closed = ["/sleep?level=1", "/wake_up", "/health/chat-small", "/metrics", "/"]
    assert [http(lab, "POST", f"http://10.77.0.100{path}", host) for path in closed] == [404] * len(closed)
    assert http(lab, "GET", "http://10.77.0.100/v1/models", {"Host": "unknown.models.lab"}) == 404
    # Past the router, straight to the group: without a key, with a wrong one, with the key of another member.
    url, body = "http://gpu-d:9000/v1/completions", {"model": "docs-writer"}
    settings = json.loads(lab.on("gpu-d", "cat", f"{FOLDER}/sleep-groups/small-2/tgs-gpu.json"))
    keys = {member["name"]: member["key"] for member in settings["members"]}
    tries = [None, "wrong", keys["chat-small"], keys["docs-writer"]]
    headers = [{"X-Sleep-Group-Key": key} if key else {} for key in tries]
    assert [http(lab, "POST", url, header, body) for header in headers] == [401, 401, 404, 200]


def test_the_ssh_key_can_do_nothing_but_its_requests(lab):
    def ssh(*args: str) -> str:
        return lab.compose(
            "run", "--rm", "--no-deps", "-T", "--entrypoint", "ssh", "scaler",
            "-o", "BatchMode=yes", *args, check=False,
        )  # fmt: skip

    assert '"copies"' in ssh("tgs@gpu-a", "list")
    for request in ("cat /etc/shadow", "sh", "list; id", "start chat-large 7", "start other-model 0", ""):
        answer = ssh("tgs@gpu-a", request)
        assert "tgs-machine: " in answer and "uid=" not in answer and "root:" not in answer, answer
    assert "tgs-machine: " in ssh("tgs@router-1", "route chat-large 8 http://elsewhere.example:80")
    assert "forwarding" in ssh("-N", "-o", "ExitOnForwardFailure=yes", "-R", "9999:localhost:22", "tgs@gpu-a")


def test_the_connection_check_works_through_a_login_and_names_what_is_wrong(lab):
    """Grafana stands for a Prometheus behind a login: its proxy asks for a token."""
    token = lab.python("""
import base64, json, time, urllib.request
login = {"Authorization": "Basic " + base64.b64encode(b"admin:lab").decode(), "Content-Type": "application/json"}
def grafana(path, body):
    url = "http://grafana:3000/api/serviceaccounts" + path
    return json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), login)))
name = f"tgs-{time.time()}"
account = grafana("", {"name": name, "role": "Viewer"})
print(grafana(f"/{account['id']}/tokens", {"name": name})["key"])
""").strip()
    script = f"""
cp -r /state/config /tmp/config && cd /tmp && umask 077 && echo {token} > token
proxy=http://grafana:3000/api/datasources/proxy/uid/prometheus
sed -i "s#url: http://prometheus:9090#url: $proxy\\n  token_file: /tmp/token#" config/company.yaml
tgs --config config check --connections
echo '---'
echo wrong > token; sed -i 's/router-2:8080/router-2:81/' config/company.yaml
tgs --config config check --connections
"""
    # /tmp: the container's own disk is read-only.
    run = ("run", "--rm", "--no-deps", "-T", "-v", f"{STATE}:/state", "-v", "/tmp", "--entrypoint", "sh", "scaler")
    good, bad = lab.compose(*run, "-c", script, check=False).split("---")
    assert "FAILED" not in good and good.count("ok ") == 17, good
    assert bad.count("FAILED") == 5 and "401" in bad and "no answer at http://router-2:81" in bad, bad
