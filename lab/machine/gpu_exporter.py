"""Stands in for the DCGM exporter: a GPU is as busy as the vLLM servers on it.

GROUP="8001:30 8002:30" describes the GPU of a sleep group: the port of each member and its memory cap."""

import json
import os
import re
import subprocess
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

MACHINE = os.environ.get("MACHINE", os.uname().nodename)
GROUP = [member.split(":") for member in os.environ.get("GROUP", "").split()]
FIRST_PORT = 9000  # of machine.json
PLACES = 8  # requests that keep a GPU fully busy


def get(port: int, path: str) -> str:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1) as page:
            return page.read().decode()
    except OSError:
        return ""


def running(port: int) -> float:
    found = re.search(r"^vllm:num_requests_running\{.*\} (\S+)", get(port, "/metrics"), re.MULTILINE)
    return float(found[1]) if found else 0


def gpus() -> list[tuple[str, float, float]]:
    """GPU, memory in use in MiB, requests that run on it."""
    if GROUP:
        awake = [
            json.loads(get(port, "/is_sleeping") or '{"is_sleeping": true}')["is_sleeping"] is False
            for port, _ in GROUP
        ]
        used = sum(float(cap) if up else 1 for (_, cap), up in zip(GROUP, awake, strict=True))
        return [("0", 1024 * used, sum(running(port) for port, _ in GROUP))]
    rows = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout.splitlines()
    return [(gpu, float(used), running(FIRST_PORT + int(gpu))) for gpu, used in (row.split(", ") for row in rows)]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        lines = []
        for gpu, used, requests in gpus():
            labels = f'{{Hostname="{MACHINE}",gpu="{gpu}"}}'
            busy = min(100, 100 * requests / PLACES)
            lines += [f"DCGM_FI_DEV_FB_USED{labels} {used}", f"DCGM_FI_DEV_GPU_UTIL{labels} {busy}"]
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(("\n".join(lines) + "\n").encode())

    def log_message(self, *_: object) -> None:
        pass


HTTPServer(("", 9400), Handler).serve_forever()
