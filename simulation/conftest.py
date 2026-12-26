"""Tools for the scenarios: change the simulation as an operator or a fault would, and look at it as a user does."""

import json
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

SIMULATION = Path(__file__).parent
STATE = SIMULATION / "state"
MACHINES = ("gpu-a", "gpu-b", "gpu-c", "gpu-d")
FOLDER = "/etc/tiered-gpu-serving"  # of `tgs files`, on each machine
ANSWERED_WITHIN_S = 10  # the longest accepted wait, one answer, and the router's two more attempts


class Simulation:
    def compose(self, *args: str, check: bool = True) -> str:
        command = ["docker", "compose", "-f", str(SIMULATION / "compose.yaml"), *args]
        done = subprocess.run(command, capture_output=True, text=True, cwd=SIMULATION.parent)
        assert not check or done.returncode == 0, f"{' '.join(args)}: {done.stderr[-2000:]}"
        return done.stdout + (done.stderr if not check else "")

    def on(self, machine: str, *command: str, check: bool = True) -> str:
        return self.compose("exec", "-T", machine, *command, check=check)

    def link(self, machine: str, state: str) -> None:
        """`down` takes a machine off the network as a power cut does: open connections hear nothing."""
        container = self.compose("ps", "-q", machine).strip()
        run = ["docker", "run", "--rm", "--privileged", f"--network=container:{container}", "--entrypoint=ip"]
        subprocess.run([*run, "tgs-simulation-machine", "link", "set", "eth0", state], check=True, capture_output=True)

    # --- The operator ---

    def edit(self, file: str, old: str, new: str) -> None:
        """Change a settings file, and bring the files of the machines up to date."""
        path = STATE / "settings" / file
        text = path.read_text()
        assert text.count(old) == 1, (file, old)
        path.write_text(text.replace(old, new))
        self.copy_files()

    def delete_record(self, deployment: str) -> str:
        """Returns the file as it was."""
        path = STATE / "settings/deployments.yaml"
        before = path.read_text()
        records = [d for d in yaml.safe_load(before)["deployments"] if d["name"] != deployment]
        path.write_text(yaml.safe_dump({"deployments": records}))
        return before

    def copy_files(self, *machines: str) -> None:
        """Run `tgs files`, then copy the folders of these machines, or of all."""
        settings = ("--settings", "/state/settings", "files", "--out", "/state/files")
        self.compose("run", "--rm", "--no-deps", "-T", "--entrypoint", "tgs", "setup", *settings)
        for machine in machines or (*MACHINES, "router-1", "router-2"):
            self.on(machine, "copy-files")

    def tgs(self, command: str, deployment: str) -> str:
        return self.compose("run", "--rm", "--no-deps", "-T", "scaler", command, deployment, "--yes")

    # --- The users ---

    def traffic(self, **rps: float) -> None:
        old = json.loads((STATE / "traffic.json").read_text()) if (STATE / "traffic.json").exists() else {}
        new = old | {name.replace("_", "-"): value for name, value in rps.items()}
        (STATE / "traffic.json").write_text(json.dumps(new))

    def requests(self, deployment: str, since: float) -> list[dict]:
        """Those that began after `since` and have ended, or should have."""
        rows = {r["id"]: r for r in map(json.loads, (STATE / "requests.jsonl").read_text().splitlines())}
        late = time.time() - ANSWERED_WITHIN_S
        own = [r for r in rows.values() if r["to"] == deployment and r["at"] >= since]
        return [r for r in own if r["status"] != "no answer yet" or r["at"] < late]

    def answers(self, deployment: str, since: float) -> Counter:
        """Status → number of requests."""
        return Counter(r["status"] for r in self.requests(deployment, since))

    def only_good_answers(self, deployment: str, since: float) -> bool:
        answers = self.answers(deployment, since)
        return bool(answers) and set(answers) == {200}

    def longest_wait(self, deployment: str, since: float) -> float:
        """For the first part of an answer."""
        return max(r["first_s"] for r in self.requests(deployment, since) if r["status"] == 200)

    def burst(self, deployment: str, count: int, hold_s: float) -> Counter:
        """So many requests at the same time: status → number of requests."""
        command = ("python3", "/simulation/client.py", deployment, str(count), str(hold_s))
        return Counter(json.loads(self.on("client", *command)))

    def long_answers(self, deployment: str, seconds: int) -> Callable[[], bool]:
        """Four requests that take so long. Call the result to wait for them: did all four arrive whole?"""
        answers = ThreadPoolExecutor(1).submit(self.burst, deployment, 4, hold_s=seconds)
        time.sleep(2)
        return lambda: answers.result() == {200: 4}

    def ask(self, deployment: str) -> int | str:
        [status] = self.burst(deployment, 1, hold_s=0)
        return status

    # --- The fleet ---

    def copies(self, deployment: str = "chat-large") -> dict[str, str]:
        """Machine and port → running or stopped, as tgs-machine reports it."""
        found = {}
        for machine in MACHINES:
            answer = self.on(machine, "env", "SSH_ORIGINAL_COMMAND=list", "tgs-machine", check=False)
            if answer.startswith("{"):
                here = [c for c in json.loads(answer)["copies"] if c["deployment"] == deployment]
                found |= {f"{machine}:{c['port']}": c["state"] for c in here}
        return found

    def running(self, deployment: str = "chat-large") -> list[str]:
        return sorted(place for place, state in self.copies(deployment).items() if state == "running")

    def routed(self, deployment: str = "chat-large", router: str = "router-2") -> list[str]:
        """Machine and port of the copies in the deployment's route. A new simulation has no route yet."""
        file = self.on(router, "cat", f"{FOLDER}/routes/{deployment}.copies.yaml", check=False)
        if not file.startswith("{"):
            return []
        services = json.loads(file)["http"]["services"]
        servers = services[f"{deployment}-copies"]["loadBalancer"]["servers"]
        return sorted(server["url"].removeprefix("http://") for server in servers)

    def balanced(self, copies: int) -> bool:
        """So many copies of chat-large run, all of them are in both routes, and they are on both machines."""
        running = self.running()
        machines = {place.split(":")[0] for place in running}
        return (
            len(running) == copies and self.routed(router="router-1") == self.routed() == running and len(machines) == 2
        )

    def scaler_log(self, since: float) -> list[dict]:
        """What the scaler logged in the rounds after `since`."""
        lines = self.compose("logs", "--no-log-prefix", "--since", str(int(since)), "scaler").splitlines()
        return [json.loads(line) for line in lines if line.startswith("{")]

    def wait(self, what: str, condition: Callable[[], object], minutes: float = 4) -> float:
        """Returns the seconds it took."""
        began = time.time()
        while not condition():
            assert time.time() - began < 60 * minutes, f"after {minutes} minutes, still not: {what}. {self.copies()}"
            time.sleep(1)
        took = time.time() - began
        print(f"\n    {took:4.0f} s until {what}", end="", flush=True)
        return took


def container(place: str) -> str:
    """The container of the copy of chat-large at this machine and port."""
    return f"tgs-chat-large_{(int(place.split(':')[1]) - 9000) // 10}-tgs-gpu-1"


@pytest.fixture(scope="session")
def simulation() -> Simulation:
    return Simulation()


@pytest.fixture(scope="module")
def first_settings(simulation):
    for file in ("company.yaml", "deployments.yaml"):
        (STATE / "settings" / file).write_text((SIMULATION / "settings" / file).read_text())
    simulation.copy_files()


@pytest.fixture
def quiet_start(simulation):
    """Each scenario of chat-large begins with little traffic. What the users saw is checked in each one."""
    simulation.traffic(chat_large=1)
    time.sleep(3)
