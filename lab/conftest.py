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


class Lab:
    def compose(self, *args: str, text: str | None = None, check: bool = True) -> str:
        command = ["docker", "compose", "-f", str(LAB / "compose.yaml"), *args]
        done = subprocess.run(command, input=text, capture_output=True, text=True, cwd=LAB.parent)
        assert not check or done.returncode == 0, f"{' '.join(args)}: {done.stderr[-2000:]}"
        return done.stdout + (done.stderr if not check else "")

    def on(self, machine: str, *command: str, check: bool = True) -> str:
        return self.compose("exec", "-T", machine, *command, check=check)

    # --- The users ---

    def traffic(self, **rps: float) -> None:
        old = json.loads((STATE / "traffic.json").read_text()) if (STATE / "traffic.json").exists() else {}
        new = old | {name.replace("_", "-"): value for name, value in rps.items()}
        (STATE / "traffic.json").write_text(json.dumps(new))

    def answers(self, deployment: str, since: float) -> Counter:
        """Status → number of requests, for those that began after `since` and have ended."""
        rows = map(json.loads, (STATE / "requests.jsonl").read_text().splitlines())
        return Counter(r["status"] for r in rows if r["to"] == deployment and r["at"] >= since)

    def python(self, code: str) -> str:
        """Run it where the users are."""
        return self.compose("exec", "-T", "client", "python3", "-", text=code)

    # --- The fleet ---

    def copies(self) -> dict[str, str]:
        """Machine and GPU → running or stopped, as tgs-machine reports it."""
        found = {}
        for machine in ("gpu-a", "gpu-b"):
            answer = self.on(machine, "env", "SSH_ORIGINAL_COMMAND=list", "tgs-machine", check=False)
            if answer.startswith("{"):
                found |= {f"{machine} {c['gpus'][0]}": c["state"] for c in json.loads(answer)["copies"]}
        return found

    def running(self) -> list[str]:
        return sorted(place for place, state in self.copies().items() if state == "running")

    def listed(self, router: str = "router-2") -> list[str]:
        """Machine and GPU of the copies in the copy list of chat-large. A new lab has no list yet."""
        file = self.on(router, "cat", "/etc/traefik/routes/chat-large.yaml", check=False)
        if not file.startswith("{"):
            return []
        route = json.loads(file)
        urls = [server["url"] for server in route["http"]["services"]["chat-large"]["loadBalancer"]["servers"]]
        return sorted(url.removeprefix("http://").replace(":900", " ") for url in urls)

    def scaler_log(self, since: float) -> list[dict]:
        """What the scaler logged in the rounds after `since`."""
        lines = self.compose("logs", "--no-log-prefix", "--since", str(int(since)), "scaler").splitlines()
        return [json.loads(line) for line in lines if line.startswith("{")]

    def set(self, file: str, old: str, new: str) -> None:
        """Edit a settings file or the compose file of a model, as an operator does."""
        path = STATE / file
        text = path.read_text()
        assert text.count(old) == 1, (file, old)
        path.write_text(text.replace(old, new))

    def wait(self, what: str, condition: Callable[[], object], minutes: float = 4) -> float:
        """Returns the seconds it took."""
        began = time.time()
        while not condition():
            assert time.time() - began < 60 * minutes, f"after {minutes} minutes, still not: {what}. {self.copies()}"
            time.sleep(1)
        took = time.time() - began
        print(f"\n    {took:4.0f} s until {what}", end="", flush=True)
        return took


@pytest.fixture(scope="session")
def lab() -> Lab:
    return Lab()
