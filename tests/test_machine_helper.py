from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "machine-helper" / "tgs-machine"

GPU_CONFIG = {
    "gpus": [0, 1, 2, 3],
    "ports": [9000, 9099],
    "compose_files": {
        "chat-large": "/srv/models/chat-large/compose.yaml",
        "search-rerank": "/srv/models/search-rerank/compose.yaml",
    },
}

FAKE_BODY = """import json, os, sys
program = os.path.basename(sys.argv[0])
argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({
        "program": program,
        "argv": argv,
        "tgs": {k: os.environ[k] for k in ("TGS_DEPLOYMENT", "TGS_NUMBER", "TGS_GPUS", "TGS_PORT") if k in os.environ},
    }) + "\\n")
with open(os.environ["FAKE_SCENARIO"], encoding="utf-8") as stream:
    scenario = json.load(stream)
if program == "nvidia-smi":
    entry = scenario.get("nvidia-smi") or {"stdout": "", "stderr": "", "code": 0}
else:
    entries = scenario.get("docker", [])
    entry = next((e for e in entries if all(token in argv for token in e.get("match", []))), None)
    if entry is None:
        sys.stderr.write("fake docker: no scenario entry for " + " ".join(argv) + "\\n")
        sys.exit(3)
sys.stdout.write(entry.get("stdout", ""))
sys.stderr.write(entry.get("stderr", ""))
sys.exit(entry.get("code", 0))
"""


@pytest.fixture
def fake_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("docker", "nvidia-smi"):
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n{FAKE_BODY}", encoding="utf-8")
        path.chmod(0o755)
    return bin_dir


def run_helper(
    tmp_path: Path,
    fake_bin: Path,
    request: str | None,
    *,
    config: dict[str, Any] | None = None,
    scenario: dict[str, Any] | None = None,
) -> tuple[subprocess.CompletedProcess[bytes], list[dict[str, Any]]]:
    config_path = tmp_path / "machine.json"
    config_path.write_text(json.dumps(config if config is not None else GPU_CONFIG), encoding="utf-8")
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario or {}), encoding="utf-8")
    log_path = tmp_path / "calls.jsonl"
    if log_path.exists():
        log_path.unlink()
    env = dict(os.environ)
    env.pop("TGS_MACHINE_CONFIG", None)
    env.pop("SSH_ORIGINAL_COMMAND", None)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["TGS_MACHINE_CONFIG"] = str(config_path)
    env["FAKE_SCENARIO"] = str(scenario_path)
    env["FAKE_LOG"] = str(log_path)
    if request is not None:
        env["SSH_ORIGINAL_COMMAND"] = request
    completed = subprocess.run(
        [str(SCRIPT)], stdin=subprocess.DEVNULL, capture_output=True, env=env, cwd=tmp_path, timeout=30
    )
    calls = [json.loads(line) for line in log_path.read_text().splitlines()] if log_path.exists() else []
    return completed, calls


# O1


def test_start_runs_exact_compose_command_with_four_variables(tmp_path: Path, fake_bin: Path) -> None:
    scenario = {"docker": [{"match": ["compose", "up"], "stdout": "", "stderr": "", "code": 0}]}
    completed, calls = run_helper(tmp_path, fake_bin, "start chat-large 2 3,1 9004", scenario=scenario)

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {"started": "tgs-chat-large-2"}
    assert calls == [
        {
            "program": "docker",
            "argv": ["compose", "-p", "tgs-chat-large-2", "-f", "/srv/models/chat-large/compose.yaml", "up", "-d"],
            "tgs": {"TGS_DEPLOYMENT": "chat-large", "TGS_NUMBER": "2", "TGS_GPUS": "3,1", "TGS_PORT": "9004"},
        }
    ]


def test_stop_runs_compose_down_with_project_and_all_variables(tmp_path: Path, fake_bin: Path) -> None:
    scenario = {"docker": [{"match": ["compose", "down"], "stdout": "", "stderr": "", "code": 0}]}
    completed, calls = run_helper(tmp_path, fake_bin, "stop chat-large 2", scenario=scenario)

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {"stopped": "tgs-chat-large-2"}
    assert len(calls) == 1
    call = calls[0]
    assert call["program"] == "docker"
    assert call["argv"] == ["compose", "-p", "tgs-chat-large-2", "-f", "/srv/models/chat-large/compose.yaml", "down"]
    assert call["tgs"]["TGS_DEPLOYMENT"] == "chat-large"
    assert call["tgs"]["TGS_NUMBER"] == "2"
    assert set(call["tgs"]) == {"TGS_DEPLOYMENT", "TGS_NUMBER", "TGS_GPUS", "TGS_PORT"}


# O2


def test_list_returns_copies_and_busy_gpus(tmp_path: Path, fake_bin: Path) -> None:
    inspected = [
        {
            "Id": "aaa",
            "Config": {
                "Labels": {
                    "tgs.deployment": "chat-large",
                    "tgs.number": "1",
                    "tgs.gpus": "0",
                    "tgs.port": "9000",
                }
            },
            "State": {"Running": True, "StartedAt": "2027-01-15T10:00:00Z"},
        },
        {
            "Id": "bbb",
            "Config": {
                "Labels": {
                    "tgs.deployment": "search-rerank",
                    "tgs.number": "2",
                    "tgs.gpus": "1,2",
                    "tgs.port": "9001",
                }
            },
            "State": {"Running": False, "StartedAt": "2027-01-15T09:00:00Z"},
        },
        {
            "Id": "ccc",
            "Config": {"Labels": {"tgs.deployment": "chat-large"}},
            "State": {"Running": True, "StartedAt": "2027-01-15T08:00:00Z"},
        },
    ]
    scenario = {
        "docker": [
            {"match": ["ps"], "stdout": '{"ID":"aaa"}\n{"ID":"bbb"}\n{"ID":"ccc"}\n'},
            {"match": ["inspect"], "stdout": json.dumps(inspected)},
        ],
        "nvidia-smi": {"stdout": "0, 2048\n1, 1024\n2, 0\n5, 1025\n"},
    }
    completed, calls = run_helper(tmp_path, fake_bin, "list", scenario=scenario)

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "copies": [
            {
                "deployment": "chat-large",
                "number": 1,
                "gpus": [0],
                "port": 9000,
                "state": "running",
                "started_at": "2027-01-15T10:00:00Z",
            },
            {
                "deployment": "search-rerank",
                "number": 2,
                "gpus": [1, 2],
                "port": 9001,
                "state": "stopped",
                "started_at": "2027-01-15T09:00:00Z",
            },
        ],
        "busy_gpus": [0, 5],
    }
    assert calls == [
        {
            "program": "docker",
            "argv": ["ps", "-a", "--filter", "label=tgs.deployment", "--format", "json"],
            "tgs": {},
        },
        {"program": "docker", "argv": ["inspect", "aaa", "bbb", "ccc"], "tgs": {}},
        {
            "program": "nvidia-smi",
            "argv": ["--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            "tgs": {},
        },
    ]


def test_list_with_no_containers_skips_inspect(tmp_path: Path, fake_bin: Path) -> None:
    scenario = {
        "docker": [{"match": ["ps"], "stdout": ""}],
        "nvidia-smi": {"stdout": "0, 0\n1, 2048\n"},
    }
    completed, calls = run_helper(tmp_path, fake_bin, "list", scenario=scenario)

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {"copies": [], "busy_gpus": [1]}
    assert [call["argv"] for call in calls] == [
        ["ps", "-a", "--filter", "label=tgs.deployment", "--format", "json"],
        ["--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
    ]


# O3


@pytest.mark.parametrize(
    "bad_request",
    [
        "start other 1 0 9000",
        "stop other 1",
        "start chat-large 1 0,4 9000",
        "start chat-large 1 0,0 9000",
        "start chat-large 1 0 8999",
        "start chat-large 1 0 9100",
        "start chat-large 0 0 9000",
        "start chat-large 1000 0 9000",
        "stop chat-large 0",
        "start chat-large 1 0",
        "start chat-large 1 0 9000 extra",
        "stop chat-large 1 extra",
        "stop chat-large",
        "list extra",
        "start chat-large 1 0,x 9000",
        "start chat-large 1 0 9000x",
        "start chat-large 1 0 9000; rm -rf /",
        "start chat-large 1 $(id) 9000",
        "start chat-large;id 1 0 9000",
        "list; id",
        "deploy chat-large",
        'start chat-large 1 0 "9000',
        pytest.param(None, id="no-request"),
    ],
)
def test_bad_requests_outside_config_are_refused_without_docker(
    tmp_path: Path, fake_bin: Path, bad_request: str | None
) -> None:
    completed, calls = run_helper(tmp_path, fake_bin, bad_request)

    assert completed.returncode == 1, bad_request
    assert completed.stdout == b"", bad_request
    assert completed.stderr.strip(), bad_request
    assert calls == [], bad_request


def test_gpu_requests_refused_when_gpu_keys_absent(tmp_path: Path, fake_bin: Path) -> None:
    route_dir = tmp_path / "routes"
    route_dir.mkdir()
    config = {"route_dir": str(route_dir), "routes": ["chat-large"]}
    for request in ("list", "start chat-large 1 0 9000", "stop chat-large 1"):
        completed, calls = run_helper(tmp_path, fake_bin, request, config=config)

        assert completed.returncode == 1, request
        assert completed.stdout == b"", request
        assert "gpus" in completed.stderr.decode(), request
        assert calls == [], request


def test_router_refuses_route_requests_outside_config_without_docker(tmp_path: Path, fake_bin: Path) -> None:
    route_dir = tmp_path / "routes"
    route_dir.mkdir()
    config = {"route_dir": str(route_dir), "routes": ["chat-large"]}
    requests = [
        "route chat-large extra",
        "route",
        "route chat-large;id",
        "route ../chat-large",
        'route "chat-large',
    ]
    for request in requests:
        completed, calls = run_helper(tmp_path, fake_bin, request, config=config)

        assert completed.returncode == 1, request
        assert completed.stdout == b"", request
        assert completed.stderr.strip(), request
        assert calls == [], request
        assert list(route_dir.iterdir()) == [], request


def test_route_refused_when_router_keys_absent(tmp_path: Path, fake_bin: Path) -> None:
    completed, calls = run_helper(
        tmp_path, fake_bin, "route chat-large 24 http://gpu-a.internal:9000", config=GPU_CONFIG
    )

    assert completed.returncode == 1
    assert completed.stdout == b""
    assert "route_dir" in completed.stderr.decode()
    assert calls == []


# O4


def router_config(route_dir: Path) -> dict:
    return {
        "route_dir": str(route_dir),
        "domain": "models.internal",
        "routes": ["chat-large"],
        "backends": ["gpu-a.internal", "gpu-b.internal"],
    }


def test_route_writes_file_atomically_with_mode_0600(tmp_path: Path, fake_bin: Path) -> None:
    route_dir = tmp_path / "routes"
    route_dir.mkdir()
    target = route_dir / "chat-large.yaml"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o644)
    old_inode = target.stat().st_ino
    request = "route chat-large 48 http://gpu-a.internal:9000 http://gpu-b.internal:9001"

    completed, calls = run_helper(tmp_path, fake_bin, request, config=router_config(route_dir))

    assert completed.returncode == 0, completed.stderr
    assert calls == []
    assert json.loads(completed.stdout) == {"written": str(target)}
    http = json.loads(target.read_text())["http"]
    assert http["routers"]["chat-large"]["rule"] == "Host(`chat-large.models.internal`) && PathPrefix(`/v1/`)"
    servers = http["services"]["chat-large"]["loadBalancer"]["servers"]
    assert servers == [{"url": "http://gpu-a.internal:9000"}, {"url": "http://gpu-b.internal:9001"}]
    assert http["middlewares"]["chat-large-limit"] == {"inFlightReq": {"amount": 48}}
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert target.stat().st_ino != old_inode
    assert sorted(path.name for path in route_dir.iterdir()) == ["chat-large.yaml"]


@pytest.mark.parametrize(
    "bad_request",
    [
        "route other 24 http://gpu-a.internal:9000",
        "route ../chat-large 24 http://gpu-a.internal:9000",
        "route chat-large 24",
        "route chat-large 0 http://gpu-a.internal:9000",
        "route chat-large 24 http://elsewhere.example:9000",
        "route chat-large 24 http://gpu-a.internal:9000 http://elsewhere.example:9000",
        "route chat-large 24 http://gpu-a.internal:9000@elsewhere.example:80",
        "route chat-large 24 https://gpu-a.internal:9000/path",
    ],
)
def test_route_refuses_other_deployments_and_machines(tmp_path: Path, fake_bin: Path, bad_request: str) -> None:
    route_dir = tmp_path / "routes"
    route_dir.mkdir()

    completed, calls = run_helper(tmp_path, fake_bin, bad_request, config=router_config(route_dir))

    assert completed.returncode == 1
    assert completed.stdout == b""
    assert completed.stderr.strip()
    assert calls == []
    assert list(route_dir.iterdir()) == []


# O5


def test_failing_compose_command_returns_exit_1_and_its_stderr(tmp_path: Path, fake_bin: Path) -> None:
    scenario = {
        "docker": [{"match": ["compose", "up"], "stdout": "", "stderr": "compose: image pull failed\n", "code": 1}]
    }

    completed, calls = run_helper(tmp_path, fake_bin, "start chat-large 1 0 9000", scenario=scenario)

    assert completed.returncode == 1
    assert completed.stdout == b""
    assert "compose: image pull failed" in completed.stderr.decode()
    assert len(calls) == 1


def test_failing_docker_ps_returns_stderr_and_skips_nvidia_smi(tmp_path: Path, fake_bin: Path) -> None:
    scenario = {
        "docker": [{"match": ["ps"], "stdout": "", "stderr": "cannot connect to docker daemon\n", "code": 1}],
        "nvidia-smi": {"stdout": "0, 0\n"},
    }

    completed, calls = run_helper(tmp_path, fake_bin, "list", scenario=scenario)

    assert completed.returncode == 1
    assert completed.stdout == b""
    assert "cannot connect to docker daemon" in completed.stderr.decode()
    assert [call["program"] for call in calls] == ["docker"]


def test_failing_nvidia_smi_returns_exit_1_and_its_stderr(tmp_path: Path, fake_bin: Path) -> None:
    scenario = {
        "docker": [{"match": ["ps"], "stdout": ""}],
        "nvidia-smi": {"stdout": "", "stderr": "nvidia-smi: driver mismatch\n", "code": 2},
    }

    completed, calls = run_helper(tmp_path, fake_bin, "list", scenario=scenario)

    assert completed.returncode == 1
    assert completed.stdout == b""
    assert "nvidia-smi: driver mismatch" in completed.stderr.decode()
    assert [call["program"] for call in calls] == ["docker", "nvidia-smi"]
