"""The sleep group's first process: llama-swap, the metrics page, changed settings, and one request to each new
member, so that no user meets a cold start."""

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CONFIG = Path("/etc/llama-swap")
RUN = Path("/run/members")
URL = "http://127.0.0.1:8080"
MEMBER_PORTS = range(8001, 8065)


def read() -> dict[str, str]:
    return {name: (CONFIG / name).read_text() for name in ("llama-swap.yaml", "auth.yaml", "warm-up.json")}


def apply(settings: dict[str, str], revision: int) -> None:
    """llama-swap follows this copy. The revision tells `member` which servers belong to earlier settings."""
    (RUN / "llama-swap.yaml").write_text(settings["llama-swap.yaml"].replace("REVISION", f"{revision:02}"))


def follow(applied: dict[str, str]) -> None:
    revision, seen = 1, applied
    asked: dict[str, str] = {}  # member → its vLLM command at the last warm-up request
    while True:
        time.sleep(5)  # llama-swap looks for a changed file every 2 s
        try:
            settings = read()
            members = json.loads(settings["warm-up.json"])
            urllib.request.urlopen(f"{URL}/health", timeout=5).close()
        except (OSError, ValueError):  # it starts, or a file is half copied
            continue
        if settings != seen:  # not all files may be there yet
            seen = settings
            continue
        if settings != applied:
            applied, revision = settings, revision % 99 + 1
            apply(settings, revision)
            asked = {member["model"]: asked.get(member["model"], "") for member in members}  # forget who left
            continue
        if only(revision):
            kill_all_but({member["model"] for member in members})
        # One after the other: vLLM measures free GPU memory while it starts.
        for member in members:
            name = member["model"]
            if asked.get(name) != member["vllm"]:
                started = time.monotonic()
                print(f"warm-up {name}: {ask(member)} after {time.monotonic() - started:.0f} s", flush=True)
                # Still the old command: llama-swap has not changed over yet. No process: it cannot start.
                asked[name] = running(name) or member["vllm"]


def only(revision: int) -> bool:
    """The servers of all earlier settings have ended."""
    for file in RUN.glob("*.lock"):
        if file.stem != f"{revision:02}":
            with open(file) as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
    return True


def running(name: str) -> str:
    """The command of its vLLM process."""
    with contextlib.suppress(OSError):
        return (RUN / f"{name}.pid").read_text().partition("\n")[2]
    return ""


def kill_all_but(members: set[str]) -> None:
    for file in RUN.glob("*.pid"):
        if file.stem not in members:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(file.read_text().split()[0]), signal.SIGKILL)
            file.unlink()


def ask(member: dict) -> str:
    headers = {"Authorization": f"Bearer {member['key']}", "Content-Type": "application/json"}
    request = urllib.request.Request(URL + member["path"], json.dumps(member["body"]).encode(), headers)
    try:
        urllib.request.urlopen(request, timeout=900).close()
        return "ready"
    except OSError as error:
        return f"failed: {error}; it starts on its next request"


first = read()
apply(first, 1)
subprocess.Popen(["member", "metrics", *map(str, MEMBER_PORTS)])
server = subprocess.Popen(["llama-swap", "-config", RUN / "llama-swap.yaml", "-listen", ":8080", "-watch-config"])
signal.signal(signal.SIGTERM, lambda *_: server.terminate())
threading.Thread(target=follow, args=(first,), daemon=True).start()
sys.exit(server.wait())
