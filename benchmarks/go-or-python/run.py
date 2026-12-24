"""What does the `member` program add to a request, and would Python do as well as Go?

    go build -o member ../../sleep-group/member.go && go build -o load load.go      (for linux)
    docker run --rm -v "$PWD:/lang" python:3.13-slim python3 /lang/run.py

`load serve` stands in for vLLM on cores 0-2, the program runs on core 3, the clients run on cores 4-8.
"""

import json
import os
import re
import signal
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
CASES = [("stream", 1), ("stream", 64), ("stream", 256), ("stream", 1000), ("short", 1), ("short", 64)]
SECONDS, ROUNDS = 5, 3
VLLM, FRONT = 21000, 22000
PROGRAMS = {"direct": None, "go": [HERE / "member"], "python": ["python3", HERE / "member.py"]}


def cpu_s(pid: int) -> float:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def rss_mb(pid: int) -> float:
    return int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1]) / 1024


def wait_for(port: int) -> None:
    for _ in range(100):
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).close()
        except OSError:
            time.sleep(0.1)
    raise SystemExit(f"nothing answers on port {port}")


def measure(who: str, kind: str, clients: int) -> dict:
    serve = ["taskset", "-c", "0-2", HERE / "load", "serve", str(VLLM)]
    port, program = VLLM, PROGRAMS[who]
    if program:
        folder, port = tempfile.mkdtemp(), FRONT
        files = ["--pid-file", f"{folder}/pid", "--log", f"{folder}/log"]
        ports = ["--vllm-port", str(VLLM), "--port", str(FRONT)]
        serve = ["taskset", "-c", "3", *program, "serve", *ports, *files, "--limit", "30s", "--", *serve]
    server = subprocess.Popen(serve, start_new_session=True)
    wait_for(port)
    before = cpu_s(server.pid)
    load = [HERE / "load", "load", f"http://127.0.0.1:{port}", str(clients), str(SECONDS), kind]
    out = subprocess.run(["taskset", "-c", "4-8", *load], capture_output=True, text=True, check=True).stdout
    found = re.search(r"count (\d+)  ([\d.]+)/s  p50 ([\d.]+) ms  p99 ([\d.]+) ms  errors (\d+)", out)
    row = dict(zip(("count", "per_s", "p50", "p99", "errors"), map(float, found.groups()), strict=True))
    if program:
        row |= {"cpu_s": cpu_s(server.pid) - before, "rss_mb": rss_mb(server.pid)}
        os.killpg(int(Path(folder, "pid").read_text().split()[0]), signal.SIGKILL)
    os.killpg(server.pid, signal.SIGKILL)
    server.wait()
    return row


for turn in range(ROUNDS):
    for kind, clients in CASES:
        for who in list(PROGRAMS)[:: -1 if turn % 2 else 1]:
            row = {"who": who, "kind": kind, "n": clients, "turn": turn}
            print(json.dumps(row | measure(who, kind, clients)), flush=True)
