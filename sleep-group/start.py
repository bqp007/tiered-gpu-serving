"""Start llama-swap, then send each member one request, so that no user meets a cold start."""

import json
import signal
import subprocess
import sys
import threading
import time
import urllib.request

CONFIG = "/etc/llama-swap"
URL = "http://127.0.0.1:8080"


def warm_up() -> None:
    while True:
        try:
            urllib.request.urlopen(f"{URL}/health", timeout=5).close()
            break
        except OSError:
            time.sleep(1)
    with open(f"{CONFIG}/warm-up.json") as file:
        members = json.load(file)
    # One after the other: vLLM measures free GPU memory while it starts.
    for member in members:
        request = urllib.request.Request(
            URL + member["path"],
            data=json.dumps(member["body"]).encode(),
            headers={"Authorization": f"Bearer {member['key']}", "Content-Type": "application/json"},
        )
        started = time.monotonic()
        try:
            urllib.request.urlopen(request, timeout=900).close()
            result = "ready"
        except OSError as error:
            result = f"failed: {error}; it starts on its next request"
        print(f"warm-up {member['model']}: {result} after {time.monotonic() - started:.0f} s", flush=True)


server = subprocess.Popen(["llama-swap", "-config", f"{CONFIG}/llama-swap.yaml", "-listen", ":8080"])
signal.signal(signal.SIGTERM, lambda *_: server.terminate())
threading.Thread(target=warm_up, daemon=True).start()
sys.exit(server.wait())
