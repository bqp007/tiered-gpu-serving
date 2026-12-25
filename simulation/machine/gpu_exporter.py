"""Stands in for the DCGM exporter: a GPU is as busy as the vLLM servers on it."""

import json
import os
import re
import subprocess
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MACHINE = os.uname().nodename
FOLDER = Path("/etc/tiered-gpu-serving")
PLACES = 8  # requests that keep a GPU fully busy


def metrics(port: int) -> str:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1) as page:
            return page.read().decode()
    except OSError:
        return ""


def awake_mib(page: str) -> float:
    """What the members of the sleep group on GPU 0 hold. An idle GPU has 1 MiB in use."""
    states = dict(re.findall(r'^tgs_gpu_state\{model_name="(.*)",state="(.*)"\}', page, re.MULTILINE))
    groups = [json.loads(file.read_text()) for file in FOLDER.glob("sleep-groups/*/tgs-gpu.json")]
    sizes = {member["name"]: member["memory_mb"] for group in groups for member in group["members"]}
    return 1 + sum(sizes[name] for name, state in states.items() if name in sizes and state not in ("off", "asleep"))


def gpus() -> list[tuple[str, float, float]]:
    """GPU, memory in use in MiB, requests that run on it."""
    found = []
    ports = json.loads((FOLDER / "machine.json").read_text())["devices"].items()
    for row in subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout.splitlines():
        gpu, used = row.split(", ")
        pages = [metrics(port) for device, port in ports if device.split(":")[0] == gpu] or [metrics(9000)]
        running = re.findall(r"^vllm:num_requests_running\{.*\} (\S+)", "\n".join(pages), re.MULTILINE)
        found.append((gpu, max(float(used), awake_mib(pages[0])), sum(map(float, running))))
    return found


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
