"""`tgs` with the real tgs-machine on each pretend machine, and a stand-in for its Docker."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from world import Metrics, World

from tgs.commands.apply import apply
from tgs.commands.files import FOLDER
from tgs.connections.demand import Demand
from tgs.connections.observer import MachineError, Observer
from tgs.settings import SleepGroup

SCRIPT = Path(__file__).parent.parent / "tgs-machine"
DOCKER = """import json, os, sys
file = os.environ["TGS_FOLDER"] + "/containers.json"  # by compose project
containers = json.load(open(file))
match sys.argv[1:]:
    case ["ps", *_]:
        print(*(project for project, container in containers.items() if container["Config"]["Labels"]))
    case ["inspect", *projects]:
        print(json.dumps([containers[project] for project in projects]))
    case ["compose", "-p", project, "-f", _, "up", "-d"]:
        labels = {f"tgs.{n}": os.environ[f"TGS_{n.upper()}"] for n in ("deployment", "version", "devices", "port")}
        state = {"Running": True, "StartedAt": "2027-01-15T09:00:00.123456789Z"}
        containers[project] = {"Config": {"Labels": labels}, "State": state}
    case ["compose", "-p", project, "down", *_]:
        del containers[project]
json.dump(containers, open(file, "w"))
"""


class RealMachines(World):
    """Each machine has its own folder, as if it were /etc/tiered-gpu-serving there."""

    def __init__(self, company, deployments, root):
        super().__init__(company, deployments)
        self.root = root
        self.in_progress = 0
        for old in [*root.glob("*/machine.json"), *root.glob("*/deployments/*")]:
            old.unlink()
        for name, script in {"docker": DOCKER, "nvidia-smi": ""}.items():
            (root / name).write_text(f"#!{sys.executable}\n{script}")
            (root / name).chmod(0o755)
        for address, files in self.files.items():
            for file, content in files.items():
                path = root / address / file
                path.parent.mkdir(parents=True, exist_ok=True)
                if file == "machine.json":
                    content = content.replace(FOLDER, str(root / address))
                path.write_text(content)
            groups = (yaml.safe_load(text)["name"] for file, text in files.items() if file.endswith("/compose.yaml"))
            containers = {project: {"Config": {"Labels": {}}} for project in groups}
            containers |= self.containers(address)
            (root / address / "containers.json").write_text(json.dumps(containers))

    def containers(self, address):
        file = self.root / address / "containers.json"
        return json.loads(file.read_text()) if file.exists() else {}

    def ask(self, user, address, request):
        folder = self.root / address
        env = {"PATH": f"{self.root}:{os.environ['PATH']}", "TGS_FOLDER": str(folder), "SSH_ORIGINAL_COMMAND": request}
        done = subprocess.run([SCRIPT], env=env, capture_output=True, text=True, timeout=30)
        if done.returncode:
            raise MachineError(f"{address}: {done.stderr}")
        answer = json.loads(done.stdout.replace(str(folder), FOLDER))
        if request == "list":
            self.copies[address] = answer["copies"]
        return answer

    def route_files(self, address):
        return [yaml.safe_load(file.read_text()) for file in (self.root / address / "routes").glob("*.yaml")]


@pytest.fixture
def run(company, deployments, tmp_path):
    """`tgs files`, copy the folders, and `tgs apply chat-small`: with some fields of its record changed."""

    def run(company=company, **changes):
        records = deployments | {"chat-small": replace(deployments["chat-small"], **changes)}
        machines = RealMachines(company, records, tmp_path)
        observer = Observer(machines.ask, machines.get)
        apply(
            company, records, "chat-small", observer, Demand(Metrics()), lambda _: True, lambda _: None, lambda _: None
        )
        return machines

    return run


def copies(machines):
    return {project for address in machines.copies for project in machines.containers(address) if "_" in project}


def test_a_deployment_goes_through_all_tiers_and_versions(run):
    sliced = {"slice": "2g.20gb", "copies": 1}
    machines = run(tier="dedicated", **sliced)
    assert copies(machines) == {"tgs-chat-small_4"} and "tgs-chat-small_4" in machines.containers("gpu-d.internal")
    machines = run(tier="warm_slice", **sliced)
    assert copies(machines) == {"tgs-chat-small_6-1"}
    before = machines.containers("gpu-c.internal")["tgs-chat-small_6-1"]
    machines = run(tier="dedicated", **sliced, serving_flags=("--seed", "1"))
    [copy] = [c for a in machines.copies for p, c in machines.containers(a).items() if p in copies(machines)]
    assert copy["Config"]["Labels"]["tgs.version"] != before["Config"]["Labels"]["tgs.version"]
    machines = run(tier="sleep_group", **sliced)
    assert copies(machines) == set()
    for router in ("router-1.internal", "router-2.internal"):
        route = json.loads((machines.root / router / "routes/chat-small.copies.yaml").read_text())
        assert route["http"]["services"]["chat-small-copies"]["loadBalancer"]["servers"] == []


@pytest.mark.parametrize(
    "gpu_type, gpus", [("H100-80GB", [4]), ("A100-80GB", [5])], ids=["no deployment uses the machine", "another GPU"]
)
def test_a_copy_that_the_settings_do_not_allow_any_more_is_replaced(run, company, gpu_type, gpus):
    assert copies(run(tier="dedicated", copies=1)) == {"tgs-chat-small_4"}
    gpu_d = replace(company.machines["gpu-d"], dedicated_gpus=tuple(gpus))
    company = replace(company, machines=company.machines | {"gpu-d": gpu_d})
    machines = run(company, tier="dedicated", copies=1, gpu_type=gpu_type)
    assert len(copies(machines)) == 1 and "tgs-chat-small_4" not in machines.containers("gpu-d.internal")


def test_a_copy_never_replaces_a_sleep_group(run, company, deployments):
    """A group may have the name of a deployment and a GPU."""
    company = replace(company, sleep_groups=company.sleep_groups | {"chat-small-4": SleepGroup("gpu-d", 1, 96)})
    machines = run(company, tier="dedicated", copies=1, sleep_groups=("chat-small-4", "small-1"))
    assert machines.containers("gpu-d.internal").keys() >= {"tgs-chat-small-4", "tgs-chat-small_4"}
