"""The users. /state/traffic.json says how many requests per second each deployment gets; each answer is one line in
/state/requests.jsonl. Like real clients, it knows only the shared address and the deployment's name."""

import http.client
import json
import random
import threading
import time
from pathlib import Path

STATE = Path("/state")
ADDRESS = "10.77.0.100"
PATHS = {"search-rerank": "/v1/rerank"}


def ask(deployment: str) -> None:
    began, first, body = time.time(), None, b""
    connection = http.client.HTTPConnection(ADDRESS, timeout=120)
    try:
        request = json.dumps({"model": deployment, "prompt": "hello", "stream": True})
        connection.request(
            "POST", PATHS.get(deployment, "/v1/completions"), request, {"Host": f"{deployment}.models.lab"}
        )
        answer = connection.getresponse()
        while part := answer.read1():
            first = first or time.time() - began
            body += part
        status = answer.status if answer.status != 200 or b"[DONE]" in body else "cut"
    except (OSError, http.client.HTTPException) as error:
        status = type(error).__name__
    finally:
        connection.close()
    end = time.time()
    row = {
        "at": round(began, 2),
        "to": deployment,
        "status": status,
        "first_s": first and round(first, 3),
        "s": round(end - began, 3),
    }
    with open(STATE / "requests.jsonl", "a") as log:
        log.write(json.dumps(row) + "\n")


due: dict[str, float] = {}
while True:
    try:
        traffic = json.loads((STATE / "traffic.json").read_text())
    except (OSError, ValueError):  # not there yet, or half written
        traffic = {}
    now = time.time()
    for deployment, rps in traffic.items():
        while rps and due.setdefault(deployment, now) <= now:
            threading.Thread(target=ask, args=(deployment,), daemon=True).start()
            due[deployment] += random.expovariate(rps)
        if not rps:
            due.pop(deployment, None)
    time.sleep(0.02)
