"""The sleep group and the access rules, in the running lab. See lab/README.md."""

import json
import time

from conftest import STATE

MEMBERS = ("search-rerank", "chat-small", "docs-writer")  # two of them fit awake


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


def group_log(lab, since: float) -> str:
    return lab.compose("logs", "--no-log-prefix", "--since", str(int(since)), "gpu-c")


def test_members_warm_up_one_after_the_other(lab):
    lab.wait("all members are warm", lambda: group_log(lab, 0).count("warm-up ") >= 3)


def test_all_members_answer_under_steady_traffic_though_only_two_fit_awake(lab):
    began = time.time()
    lab.traffic(search_rerank=0.2, chat_small=0.2, docs_writer=0.2)
    time.sleep(90)
    lab.traffic(search_rerank=0, chat_small=0, docs_writer=0)
    time.sleep(15)
    answers = {member: lab.answers(member, began) for member in MEMBERS}
    assert all(set(a) == {200} and a[200] > 5 for a in answers.values()), answers


def test_a_killed_vllm_starts_again_on_its_next_request(lab):
    assert ask(lab, "docs-writer") == 200
    lab.on("gpu-c", "sh", "-c", "kill -9 $(head -1 /run/members/docs-writer.pid)")
    time.sleep(3)
    assert ask(lab, "docs-writer") == 200


def test_the_container_restarts_and_every_member_comes_back(lab):
    lab.compose("restart", "gpu-c")
    restarted = time.time()
    lab.wait("the first member answers", lambda: ask(lab, "search-rerank") == 200)
    assert [ask(lab, member) for member in MEMBERS] == [200, 200, 200]
    lab.wait("all members are warm", lambda: group_log(lab, restarted - 5).count("warm-up ") >= 3)


def test_a_member_leaves_and_joins_without_a_restart(lab):
    write = ("run", "--rm", "--no-deps", "-T", "--entrypoint", "sh", "setup", "-c")
    command = "tgs --config /state/config sleep-group small-models --out /groups >/dev/null"
    lab.set("config/groups.yaml", ", docs-writer: 40", "")
    lab.compose(*write, command)
    lab.wait("docs-writer has gone", lambda: "docs-writer" not in lab.on("gpu-c", "ls", "/run/members"))
    assert ask(lab, "chat-small") == 200
    joined = time.time()
    lab.set("config/groups.yaml", "chat-small: 30", "chat-small: 30, docs-writer: 40")
    lab.compose(*write, f"{command}; for r in 1 2; do cp /groups/small-models/router/*.yaml /routes-$r/; done")
    lab.wait("docs-writer is warm again", lambda: "warm-up docs-writer: ready" in group_log(lab, joined))
    assert [ask(lab, member) for member in MEMBERS] == [200, 200, 200]


def test_only_the_api_of_the_models_is_reachable(lab):
    host = {"Host": "chat-small.models.lab"}
    closed = ["/sleep?level=1", "/wake_up", "/api/models/unload", "/upstream/chat-small/health", "/metrics", "/"]
    assert [http(lab, "POST", f"http://10.77.0.100{path}", host) for path in closed] == [404] * len(closed)
    assert http(lab, "GET", "http://10.77.0.100/v1/models", {"Host": "unknown.models.lab"}) == 404
    # Past the router, straight to the group: without a key, with a wrong one, with the key of another member.
    url, body = "http://gpu-c:8080/v1/completions", {"model": "docs-writer"}
    auth = lab.on("gpu-c", "cat", "/etc/llama-swap/warm-up.json")
    keys = {entry["model"]: entry["key"] for entry in json.loads(auth)}
    tries = [None, "wrong", keys["chat-small"], keys["docs-writer"]]
    headers = [{"Authorization": f"Bearer {key}"} if key else {} for key in tries]
    statuses = [http(lab, "POST", url, header, body) for header in headers]
    assert statuses[3] == 200 and all(status in (401, 403) for status in statuses[:3]), statuses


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
    run = (
        "run",
        "--rm",
        "--no-deps",
        "-T",
        "-v",
        f"{STATE}:/state",
        "-v",
        "/tmp",  # the container's own disk is read-only
        "--entrypoint",
        "sh",
        "scaler",
        "-c",
        script,
    )
    good, bad = lab.compose(*run, check=False).split("---")
    assert "FAILED" not in good and good.count("ok ") == 10, good
    assert bad.count("FAILED") == 5 and "401" in bad and "no answer at http://router-2:81" in bad, bad
