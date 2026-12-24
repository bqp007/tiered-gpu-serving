"""Tools for the scenarios: they change the lab as an operator or a fault would, and look at it as a user does."""

import json
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

LAB = Path(__file__).parent
STATE = LAB / "state"
MACHINES = ("gpu-a", "gpu-b", "gpu-c", "gpu-d")
FOLDER = "/etc/tiered-gpu-serving"  # of `tgs files`, on each machine
ANSWERED_WITHIN_S = 7  # the longest accepted wait and one answer


class Lab:
    def compose(self, *args: str, text: str | None = None, check: bool = True) -> str:
        command = ["docker", "compose", "-f", str(LAB / "compose.yaml"), *args]
        done = subprocess.run(command, input=text, capture_output=True, text=True, cwd=LAB.parent)
        assert not check or done.returncode == 0, f"{' '.join(args)}: {done.stderr[-2000:]}"
        return done.stdout + (done.stderr if not check else "")

    def on(self, machine: str, *command: str, check: bool = True) -> str:
        return self.compose("exec", "-T", machine, *command, check=check)

    def link(self, machine: str, state: str) -> None:
        """`down` takes a machine off the network as a power cut does: open connections hear nothing."""
        container = self.compose("ps", "-q", machine).strip()
        run = ["docker", "run", "--rm", "--privileged", f"--network=container:{container}", "--entrypoint=ip"]
        subprocess.run([*run, "tgs-lab-machine", "link", "set", "eth0", state], check=True, capture_output=True)

    # --- The operator ---

    def set(self, file: str, old: str, new: str) -> None:
        """Edit a settings file, and bring the files of the machines up to date."""
        path = STATE / "config" / file
        text = path.read_text()
        assert text.count(old) == 1, (file, old)
        path.write_text(text.replace(old, new))
        self.copy_files()

    def copy_files(self, *machines: str) -> None:
        """Run `tgs files`, then copy the folders of these machines, or of all."""
        settings = ("--config", "/state/config", "files", "--out", "/state/files")
        self.compose("run", "--rm", "--no-deps", "-T", "--entrypoint", "tgs", "setup", *settings)
        for machine in machines or (*MACHINES, "router-1", "router-2"):
            self.on(machine, "copy-files")

    def apply(self, deployment: str) -> str:
        return self.compose("run", "--rm", "--no-deps", "-T", "scaler", "apply", deployment, "--yes")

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

    def burst(self, deployment: str, count: int, hold_s: float) -> Counter:
        """So many requests at the same time."""
        answers = self.python(f"""
import collections, http.client, json, threading
seen = collections.Counter()
def ask():
    c = http.client.HTTPConnection("10.77.0.100", timeout=60)
    c.request("POST", "/v1/completions", json.dumps({{"hold_s": {hold_s}}}), {{"Host": "{deployment}.models.lab"}})
    seen[c.getresponse().status] += 1
threads = [threading.Thread(target=ask) for _ in range({count})]
[t.start() for t in threads]; [t.join() for t in threads]
print(json.dumps(seen))
""")
        return Counter({int(status): n for status, n in json.loads(answers).items()})

    def python(self, code: str) -> str:
        """Run it where the users are."""
        return self.compose("exec", "-T", "client", "python3", "-", text=code)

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
        """Machine and port of the copies in the deployment's route. A new lab has no route yet."""
        file = self.on(router, "cat", f"{FOLDER}/routes/{deployment}.copies.yaml", check=False)
        if not file.startswith("{"):
            return []
        services = json.loads(file)["http"]["services"]
        servers = services[f"{deployment}-copies"]["loadBalancer"]["servers"]
        return sorted(server["url"].removeprefix("http://") for server in servers)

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


def container(place: str, deployment: str = "chat-large") -> str:
    """The container of the copy on a whole GPU."""
    return f"tgs-{deployment}-{(int(place.split(':')[1]) - 9000) // 10}-tgs-gpu-1"


@pytest.fixture(scope="session")
def lab() -> Lab:
    return Lab()
