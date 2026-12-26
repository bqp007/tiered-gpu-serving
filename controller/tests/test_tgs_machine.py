"""tgs-machine as sshd runs it: a request in SSH_ORIGINAL_COMMAND, with stand-ins for docker and nvidia-smi."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tgs.commands.files import machine_settings, version

SCRIPT = Path(__file__).parent.parent / "tgs-machine"
DEVICES = {"0": 9000, "1": 9010, "2": 9020, "3": 9030, "5:1": 9051}
GPU_MACHINE = {"devices": DEVICES, "compose_files": {"chat": "chat.yaml"}}
STAND_IN = """import json, os, sys
name = os.path.basename(sys.argv[0])
variables = {k: v for k, v in os.environ.items() if k.startswith("TGS_") and k != "TGS_FOLDER"}
with open("calls", "a") as calls:
    print(json.dumps([[name, *sys.argv[1:]], variables]), file=calls)
answers = json.load(open("answers"))
sys.stdout.write(answers.get(name if name == "nvidia-smi" else "logs" if "logs" in sys.argv else sys.argv[1], ""))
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
        env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "TGS_FOLDER": str(tmp_path)}
        if request is not None:
            env["SSH_ORIGINAL_COMMAND"] = request
        done = subprocess.run([SCRIPT], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30)
        return done, [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]

    return run


def test_a_copy_is_named_after_its_first_device(machine):
    done, calls = machine("start chat 3,1")
    assert done.returncode == 0, done.stderr
    command, variables = calls[-1]
    assert command == ["docker", "compose", "-p", "tgs-chat_3", "-f", "chat.yaml", "up", "-d"]
    assert variables.pop("TGS_VERSION")
    assert variables == {"TGS_DEPLOYMENT": "chat", "TGS_DEVICES": "3,1", "TGS_PORT": "9030"}
    _, [*_, [command, variables]] = machine("start chat 5:1")  # a slice
    assert command[3] == "tgs-chat_5-1" and (variables["TGS_DEVICES"], variables["TGS_PORT"]) == ("5:1", "9051")


def test_only_a_copy_of_tgs_can_be_stopped(machine):
    """machine.json names neither this deployment nor its GPU any more."""
    labels = {"tgs.deployment": "old", "tgs.version": "1", "tgs.devices": "4,7", "tgs.port": "9040"}
    state = {"Running": True, "StartedAt": "2027-01-15T09:00:00Z"}
    answers = {"ps": "aaa\n", "inspect": json.dumps([{"Config": {"Labels": labels}, "State": state}])}
    done, [_, _, *calls] = machine("stop old 4", **answers, logs="out of memory\n")
    assert json.loads(done.stdout) == {"log": "out of memory\n"}
    compose = ["docker", "compose", "-p", "tgs-old_4"]
    assert [command for command, _ in calls] == [
        [*compose, "logs", "--no-log-prefix", "--tail", "20"],
        [*compose, "down", "--remove-orphans", "--timeout", "30"],
    ]
    for request in ("stop old 7", "stop chat 4"):
        done, calls = machine(request, **answers)
        assert "no copy of" in done.stderr and not any("compose" in command for command, _ in calls)


def test_list_shows_the_copies_of_tgs_and_every_gpu_in_use(machine, tmp_path):
    _, [*_, [_, variables]] = machine("start chat 1,2")
    labels = {f"tgs.{name[4:].lower()}": value for name, value in variables.items()}
    state = {"Running": False, "StartedAt": "2027-01-15T09:00:00Z"}
    by_hand = {"Config": {"Labels": {"tgs.deployment": "chat"}}, "State": state}
    copies = json.dumps([{"Config": {"Labels": labels}, "State": state}, by_hand])
    answers = {"ps": "aaa\nbbb\n", "inspect": copies, "nvidia-smi": "0, 2048\n1, 1024\n5, 1025\n"}
    done, _ = machine("list", **answers)
    [copy] = json.loads(done.stdout)["copies"]
    assert copy == {
        "deployment": "chat", "current": True, "devices": ["1", "2"], "port": 9010, "state": "stopped",
        "started_at": "2027-01-15T09:00:00Z",
    }  # fmt: skip
    assert json.loads(done.stdout)["busy"] == ["0", "5"]
    (tmp_path / "chat.yaml").write_text("services: {changed: {}}")
    done, _ = machine("list", **answers)
    assert not json.loads(done.stdout)["copies"][0]["current"]  # `tgs` replaces it
    (tmp_path / "chat.yaml").unlink()
    done, _ = machine("list", **answers)
    assert not json.loads(done.stdout)["copies"][0]["current"]  # the other copies on the machine are still shown
    done, calls = machine("start chat 0,2", **answers)
    assert "0,2 is taken by a copy of chat" in done.stderr and not any("compose" in call for call, _ in calls)


@pytest.mark.parametrize(
    "request_",
    [
        None, "deploy chat", "list extra", 'start chat "0', "start chat", "start chat 0 extra", "start other 0",
        "start chat 4", "start chat 0,4", "start chat 0,0", "start chat 5", "start chat 0; reboot",
        "start chat $(id)", "stop chat", "route chat http://gpu-a:9000",
    ],
)  # fmt: skip
def test_a_request_that_machine_json_does_not_cover_runs_nothing(machine, request_):
    done, calls = machine(request_)
    assert (done.returncode, done.stdout, calls) == (1, "", [])
    assert done.stderr.startswith("tgs-machine: ")  # a refusal, not a crash


def test_config_shows_the_version_of_each_file(machine):
    done, _ = machine("config")
    assert json.loads(done.stdout) == GPU_MACHINE | {"versions": {"chat": version("services: {}")}}


def test_a_failed_command_gives_its_own_error_text(machine):
    done, _ = machine("start chat 0", error="image pull failed")
    assert (done.returncode, done.stdout) == (1, "") and "image pull failed" in done.stderr


@pytest.fixture
def router(machine, tmp_path, company, deployments):
    (tmp_path / "routes").mkdir()
    route = machine_settings(company, deployments)["router-1.internal"]["routes"]["chat-large"]
    config = {"routes": {"chat-large": route}, "backends": ["gpu-a", "gpu-b"]}
    return lambda request: machine(request, config)[0]


def test_a_route_replaces_the_old_file_in_one_step(router, tmp_path):
    file = tmp_path / "routes" / "chat-large.copies.yaml"
    file.write_text("old")
    with file.open() as reader:  # as Traefik might, in the middle of a read
        assert router("route chat-large http://gpu-a:9000 http://gpu-b:9010").returncode == 0
        assert reader.read() == "old"
    http = json.loads(file.read_text())["http"]
    for service in ("chat-large-with-room", "chat-large-copies"):
        servers = http["services"][service]["loadBalancer"]["servers"]
        assert servers == [{"url": "http://gpu-a:9000"}, {"url": "http://gpu-b:9010"}]
    assert [path.name for path in file.parent.iterdir()] == [file.name]


def test_the_route_of_a_deployment_that_machine_json_does_not_name_any_more_can_go(router, tmp_path):
    files = [tmp_path / "routes" / name for name in ("old.copies.yaml", "old.yaml", "chat-large.copies.yaml")]
    for file in files:
        file.write_text("{}")
    assert router("unroute old").returncode == 0 and router("unroute old").returncode == 0
    assert [file.exists() for file in files] == [False, True, True]


@pytest.mark.parametrize(
    "request_",
    [
        "route other http://gpu-a:9000", "route ../chat-large http://gpu-a:9000", "route",
        "route chat-large http://elsewhere:9000", "route chat-large http://gpu-a:9000 http://elsewhere:9000",
        "list", "start chat 0", "route chat-large http://gpu-a:9000@elsewhere:80",
        "route chat-large http://gpu-a:9000/path", "unroute", "unroute ../machine.json", "unroute chat-large extra",
    ],
)  # fmt: skip
def test_a_router_takes_only_its_own_routes_to_its_own_machines(router, tmp_path, request_):
    done = router(request_)
    assert (done.returncode, done.stdout) == (1, "") and done.stderr.startswith("tgs-machine: ")
    assert not list((tmp_path / "routes").iterdir())
