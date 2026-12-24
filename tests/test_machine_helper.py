"""tgs-machine as sshd runs it: a request in SSH_ORIGINAL_COMMAND, with stand-ins for docker and nvidia-smi."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "machine-helper" / "tgs-machine"
GPU_MACHINE = {"gpus": [0, 1, 2, 3], "first_port": 9000, "compose_files": {"chat": "chat.yaml"}}
STAND_IN = """import json, os, sys
name = os.path.basename(sys.argv[0])
variables = {k: v for k, v in os.environ.items() if k.startswith("TGS_") and k != "TGS_MACHINE_CONFIG"}
with open("calls", "a") as calls:
    print(json.dumps([[name, *sys.argv[1:]], variables]), file=calls)
answers = json.load(open("answers"))
sys.stdout.write(answers.get(name if name == "nvidia-smi" else sys.argv[1], ""))
if "error" in answers:
    sys.exit(answers["error"])
"""


@pytest.fixture
def machine(tmp_path):
    (tmp_path / "chat.yaml").write_text("services: {}")
    for name in ("docker", "nvidia-smi"):
        (tmp_path / name).write_text(f"#!{sys.executable}\n{STAND_IN}")
        (tmp_path / name).chmod(0o755)

    def run(request, config=GPU_MACHINE, **answers):
        (tmp_path / "answers").write_text(json.dumps(answers))
        (tmp_path / "calls").write_text("")
        (tmp_path / "machine.json").write_text(json.dumps(config))
        env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "TGS_MACHINE_CONFIG": str(tmp_path / "machine.json")}
        if request is not None:
            env["SSH_ORIGINAL_COMMAND"] = request
        done = subprocess.run([SCRIPT], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30)
        return done, [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]

    return run


def test_a_copy_is_named_after_its_first_gpu(machine):
    done, calls = machine("start chat 3,1")
    compose = ["docker", "compose", "-p", "tgs-chat-3", "-f", "chat.yaml"]
    assert done.returncode == 0, done.stderr
    [[command, variables]] = calls
    version = variables.pop("TGS_VERSION")
    assert command == [*compose, "up", "-d"]
    assert variables == {"TGS_DEPLOYMENT": "chat", "TGS_GPUS": "3,1", "TGS_PORT": "9003"}
    _, calls = machine("stop chat 3")
    # Compose reads the file on `down` too, so every variable has a value.
    assert calls == [[[*compose, "down", "--remove-orphans"], variables | {"TGS_GPUS": "3", "TGS_VERSION": version}]]


def test_list_shows_the_scalers_copies_and_every_gpu_in_use(machine, tmp_path):
    _, [[_, variables]] = machine("start chat 1,2")
    labels = {f"tgs.{name[4:].lower()}": value for name, value in variables.items()}
    state = {"Running": False, "StartedAt": "2027-01-15T09:00:00Z"}
    by_hand = {"Config": {"Labels": {"tgs.deployment": "chat"}}, "State": state}
    copies = json.dumps([{"Config": {"Labels": labels}, "State": state}, by_hand])
    answers = {"ps": "aaa\nbbb\n", "inspect": copies, "nvidia-smi": "0, 2048\n1, 1024\n5, 1025\n"}
    done, _ = machine("list", **answers)
    [copy] = json.loads(done.stdout)["copies"]
    assert copy == {
        "deployment": "chat", "current": True, "gpus": [1, 2], "port": 9001, "state": "stopped",
        "started_at": "2027-01-15T09:00:00Z",
    }  # fmt: skip
    assert json.loads(done.stdout)["busy_gpus"] == [0, 5]
    (tmp_path / "chat.yaml").write_text("services: {changed: {}}")
    done, _ = machine("list", **answers)
    assert not json.loads(done.stdout)["copies"][0]["current"]  # the scaler replaces it


@pytest.mark.parametrize(
    "request_",
    [
        None, "deploy chat", "list extra", 'start chat "0', "start chat", "start chat 0 extra", "start other 0",
        "start chat 4", "start chat 0,4", "start chat 0,0", "start chat 0,x", "start chat 0; reboot",
        "start chat $(id)", "stop other 0", "stop chat 4", "stop chat", "route chat 24 http://gpu-a:9000",
    ],
)  # fmt: skip
def test_a_request_that_machine_json_does_not_cover_runs_nothing(machine, request_):
    done, calls = machine(request_)
    assert (done.returncode, done.stdout, calls) == (1, "", [])
    assert done.stderr.startswith("tgs-machine: ")  # a refusal, not a crash


def test_a_failed_command_gives_its_own_error_text(machine):
    done, _ = machine("start chat 0", error="image pull failed")
    assert (done.returncode, done.stdout) == (1, "") and "image pull failed" in done.stderr


@pytest.fixture
def router(machine, tmp_path):
    (tmp_path / "routes").mkdir()
    allowed = {"domain": "models.test", "routes": ["chat"], "backends": ["gpu-a", "gpu-b"]}
    config = allowed | {"route_dir": str(tmp_path / "routes")}
    return lambda request: machine(request, config)[0]


def test_a_route_replaces_the_old_file_in_one_step(router, tmp_path):
    file = tmp_path / "routes" / "chat.yaml"
    file.write_text("old")
    with file.open() as reader:  # as Traefik might, in the middle of a read
        assert router("route chat 48 http://gpu-a:9000 http://gpu-b:9001").returncode == 0
        assert reader.read() == "old"
    http = json.loads(file.read_text())["http"]
    servers = http["services"]["chat"]["loadBalancer"]["servers"]
    assert servers == [{"url": "http://gpu-a:9000"}, {"url": "http://gpu-b:9001"}]
    assert http["middlewares"]["chat-limit"] == {"inFlightReq": {"amount": 48}}
    assert [path.name for path in file.parent.iterdir()] == ["chat.yaml"]


@pytest.mark.parametrize(
    "request_",
    [
        "route other 24 http://gpu-a:9000", "route cha 24 http://gpu-a:9000", "route ../chat 24 http://gpu-a:9000",
        "route chat", "route chat 0 http://gpu-a:9000", "route chat 24 http://elsewhere:9000",
        "route chat 24 http://gpu-a:9000 http://elsewhere:9000", "route chat 24 http://gpu-a:9000@elsewhere:80",
        "route chat 24 http://gpu-a:9000/path", "list", "start chat 0",
    ],
)  # fmt: skip
def test_a_router_takes_only_its_own_routes_to_its_own_machines(router, tmp_path, request_):
    done = router(request_)
    assert (done.returncode, done.stdout) == (1, "") and done.stderr.startswith("tgs-machine: ")
    assert not list((tmp_path / "routes").iterdir())
