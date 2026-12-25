"""The sleep groups and the access rules, in the running simulation. See simulation/README.md."""

import json
import time
from collections import Counter

import pytest
from conftest import FOLDER, MACHINES, STATE

MEMBERS = ("search-rerank", "chat-small", "docs-writer")
GROUPS = {"gpu-c": "small-1", "gpu-d": "small-2"}
ACCEPTED_WAIT_S = 5  # of each one, in settings/deployments.yaml
ONE_GPU_REFUSES = 0.01  # at most: all three members then share one GPU, on which two fit
SETTLE_S = 8  # the client's requests end, and Traefik's health checks come round


def status(simulation, method: str, url: str, *options: str) -> int:
    """Of one request with curl from a machine of the simulation. 0: no connection."""
    curl = ("curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-m", "60", "-X", method)
    return int(simulation.on("gpu-a", *curl, *options, url, check=False)[:3])


def ready(simulation, *machines: str) -> bool:
    """All members of these groups can answer without a load from disk."""
    pages = [f"http://{machine}:9000/health/{member}" for machine in machines for member in MEMBERS]
    return all(status(simulation, "GET", page) == 200 for page in pages)


def kill_vllm(simulation, machine: str, member: str) -> None:
    events = map(json.loads, (STATE / machine / "events.log").read_text().splitlines())
    pid = [e["pid"] for e in events if e["member"] == member and e["event"] == "started"][-1]
    simulation.on(machine, "docker", "exec", f"tgs-{GROUPS[machine]}-tgs-gpu-1", "sh", "-c", f"kill -9 {pid}")


@pytest.fixture
def requests_since(simulation):
    """Light traffic for all members, from working groups. A call stops it, and gives the requests since a moment."""
    simulation.wait("both groups are ready", lambda: ready(simulation, "gpu-c", "gpu-d"))
    simulation.traffic(search_rerank=0.5, chat_small=0.3, docs_writer=0.3)
    time.sleep(SETTLE_S)

    def stop(moment: float) -> dict[str, list[dict]]:
        simulation.traffic(search_rerank=0, chat_small=0, docs_writer=0)
        time.sleep(SETTLE_S)
        return {member: simulation.requests(member, moment) for member in MEMBERS}

    yield stop
    simulation.traffic(search_rerank=0, chat_small=0, docs_writer=0)


def show(found: dict[str, list[dict]]) -> None:
    for member, rows in found.items():
        waits = [r["first_s"] for r in rows if r["status"] == 200]
        bad = [r["status"] for r in rows if r["status"] != 200]
        print(f"\n    {member}: {len(rows)} requests, longest wait {max(waits):.1f} s, not answered: {bad}", end="")


def check_answers(
    found: dict[str, list[dict]], limit_s: float = ACCEPTED_WAIT_S, cut: int = 0, refused_share: float = 0
) -> None:
    """Every request got its answer, but for `cut` ones per member whose answer had begun, and this share of refusals:
    429 after the whole wait, or 503 where no copy is loaded."""
    show(found)
    for rows in found.values():
        seen = Counter(r["status"] for r in rows)
        assert seen.keys() <= {200, 429, 503, "cut"} and seen[200] > 0
        assert seen["cut"] <= cut and seen[429] + seen[503] <= refused_share * len(rows)
        assert max(r["first_s"] for r in rows if r["status"] != "cut") < limit_s + 1  # 1 s for the router


def test_members_that_do_not_fit_together_take_turns(simulation, requests_since):
    began = time.time()
    time.sleep(60)
    check_answers(requests_since(began))


def test_on_crowded_gpus_busy_models_pause_so_that_nobody_is_refused(simulation, requests_since):
    simulation.traffic(search_rerank=4, chat_small=4, docs_writer=4)  # each member always has requests in progress
    began = time.time()
    time.sleep(40)
    check_answers(requests_since(began), refused_share=ONE_GPU_REFUSES)


def test_a_crashed_server_costs_one_wake(simulation, requests_since):
    began = time.time()
    for _ in range(3):
        kill_vllm(simulation, "gpu-d", "docs-writer")
        time.sleep(15)
    check_answers(requests_since(began), cut=6, refused_share=ONE_GPU_REFUSES)  # a server that loads holds its room


def test_a_frozen_server_is_found_and_the_second_copy_answers(simulation, requests_since):
    fault = STATE / "gpu-d/docs-writer.frozen"
    began = time.time()
    fault.touch()
    time.sleep(25)
    fault.unlink()
    check_answers(requests_since(began), limit_s=7 + ACCEPTED_WAIT_S, refused_share=ONE_GPU_REFUSES)
    simulation.wait("both groups are ready", lambda: ready(simulation, "gpu-c", "gpu-d"))


@pytest.mark.parametrize("machine", ["gpu-c", "gpu-d"])
def test_a_machine_without_power_leaves_its_members_to_the_other_one(simulation, requests_since, machine):
    simulation.traffic(search_rerank=3)  # the router always has a recent connection to each group
    simulation.link(machine, "down")  # no answer and no refusal, also not on open connections
    lost = time.time()  # the requests before had reached it: they are lost with it
    time.sleep(30)
    found = requests_since(lost)
    simulation.link(machine, "up")
    check_answers(found, refused_share=ONE_GPU_REFUSES)


def test_during_an_update_of_a_group_the_other_one_answers(simulation, requests_since):
    began = time.time()
    file = f"{FOLDER}/sleep-groups/{GROUPS['gpu-c']}/compose.yaml"
    simulation.on("gpu-c", "docker", "compose", "-f", file, "up", "-d", "--force-recreate")
    simulation.wait("the updated group is ready", lambda: ready(simulation, "gpu-c"))
    time.sleep(10)
    check_answers(requests_since(began), refused_share=ONE_GPU_REFUSES)


def test_without_any_copy_the_answer_is_503_at_once(simulation):
    simulation.wait("both groups are ready", lambda: ready(simulation, "gpu-c", "gpu-d"))
    for machine in ("gpu-c", "gpu-d"):
        kill_vllm(simulation, machine, "docs-writer")
    began = time.time()
    assert simulation.ask("docs-writer") == 503 and time.time() - began < 3
    simulation.wait("it has loaded from disk", lambda: simulation.ask("docs-writer") == 200)


def test_a_member_leaves_and_joins_while_the_others_go_on(simulation, requests_since):
    simulation.traffic(chat_small=0)
    began = time.time()
    records = STATE / "settings/deployments.yaml"
    before = records.read_text()
    first, member, *others = before.split("  - name: ")[1:]
    assert member.startswith("chat-small")
    rest = member[member.index("  - {") :]
    records.write_text(f"deployments:\n  - name: {first}{rest}")
    simulation.copy_files()
    simulation.wait("chat-small has left", lambda: simulation.ask("chat-small") == 404)
    time.sleep(5)
    records.write_text(before)
    for machine in GROUPS:  # one after the other: a load can take room that awake members need
        simulation.copy_files(machine)
        simulation.wait(f"it has loaded on {machine}", lambda m=machine: ready(simulation, m))
    simulation.copy_files("router-1", "router-2")
    simulation.wait("chat-small answers again", lambda: simulation.ask("chat-small") == 200)
    found = requests_since(began)
    del found["chat-small"]
    check_answers(found)


def test_only_the_api_of_the_models_is_reachable(simulation):
    router, small = "http://10.77.0.100", ("-H", "Host: chat-small.models.test")
    for path in ("/sleep?level=1", "/wake_up", "/health/chat-small", "/metrics", "/"):
        assert status(simulation, "POST", router + path, *small) == 404, path
    assert status(simulation, "GET", f"{router}/v1/models", "-H", "Host: unknown.models.test") == 404

    # Past the router, straight to the group.
    settings = json.loads(simulation.on("gpu-d", "cat", f"{FOLDER}/sleep-groups/small-2/tgs-gpu.json"))
    keys = {member["name"]: member["key"] for member in settings["members"]}

    def ask_docs_writer(*key: str) -> int:
        return status(simulation, "POST", "http://gpu-d:9000/v1/completions", *key, "-d", '{"model": "docs-writer"}')

    assert ask_docs_writer() == 401
    assert ask_docs_writer("-H", "X-Sleep-Group-Key: wrong") == 401
    assert ask_docs_writer("-H", f"X-Sleep-Group-Key: {keys['chat-small']}") == 404
    assert ask_docs_writer("-H", f"X-Sleep-Group-Key: {keys['docs-writer']}") == 200


def test_the_ssh_key_can_do_nothing_but_its_requests(simulation):
    def ssh(*args: str) -> str:
        return simulation.compose(
            "run", "--rm", "--no-deps", "-T", "--entrypoint", "ssh", "scaler",
            "-o", "BatchMode=yes", *args, check=False,
        )  # fmt: skip

    assert '"copies"' in ssh("tgs@gpu-a", "list")
    for request in ("cat /etc/shadow", "sh", "list; id", "start chat-large 7", "start other-model 0", ""):
        answer = ssh("tgs@gpu-a", request)
        assert "tgs-machine: " in answer and "uid=" not in answer and "root:" not in answer, answer
    assert "tgs-machine: " in ssh("tgs@router-1", "route chat-large 8 http://elsewhere.example:80")
    assert "forwarding" in ssh("-N", "-o", "ExitOnForwardFailure=yes", "-R", "9999:localhost:22", "tgs@gpu-a")


def test_the_connection_check_works_through_a_login_and_names_what_is_wrong(simulation):
    """Grafana stands for a Prometheus behind a login: its proxy asks for a token."""

    def grafana(path: str, body: dict) -> dict:
        login = ("-u", "admin:simulation", "-H", "Content-Type: application/json", "-d", json.dumps(body))
        return json.loads(
            simulation.on("gpu-a", "curl", "-s", *login, f"http://grafana:3000/api/serviceaccounts{path}")
        )

    name = f"tgs-{time.time()}"
    account = grafana("", {"name": name, "role": "Viewer"})
    token = grafana(f"/{account['id']}/tokens", {"name": name})["key"]
    script = f"""
cp -r /state/settings /tmp/config && cd /tmp && umask 077 && echo {token} > token
proxy=http://grafana:3000/api/datasources/proxy/uid/prometheus
sed -i "s#url: http://prometheus:9090#url: $proxy\\n  token_file: /tmp/token#" settings/company.yaml
tgs --settings config check --connections
echo '---'
echo wrong > token; sed -i 's/router-2:8080/router-2:81/' settings/company.yaml
tgs --settings config check --connections
"""
    # /tmp: the container's own disk is read-only.
    run = ("run", "--rm", "--no-deps", "-T", "-v", f"{STATE}:/state", "-v", "/tmp", "--entrypoint", "sh", "scaler")
    good, bad = simulation.compose(*run, "-c", script, check=False).split("---")
    assert "FAILED" not in good, good
    for what in ("Prometheus: gpu_utilization", "gpu-a: tgs-machine", "router-2: sleep groups", "chat-large: copies"):
        assert f"ok      {what}" in good, good
    assert "FAILED  Prometheus: gpu_utilization" in bad and "401" in bad, bad
    assert "FAILED  router-2: Traefik's API: no answer at http://router-2:81" in bad, bad
    for machine in (*MACHINES, "router-1", "router-2"):
        assert f"ok      {machine}: tgs-machine" in bad, bad  # what works is not blamed
