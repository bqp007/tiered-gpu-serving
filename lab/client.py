"""The users. /state/traffic.json says how many requests per second each deployment gets. Each request has two lines in
/state/requests.jsonl, one when it begins and one when it ends. Like real clients, it knows only the shared address and
the deployment's name."""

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
    row = {"id": random.getrandbits(48), "at": round(began, 2), "to": deployment}
    row |= {"status": "no answer yet", "first_s": None}
    write(row)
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
        status = "cut" if body else type(error).__name__
    finally:
        connection.close()
    write(row | {"status": status, "first_s": first and round(first, 3), "s": round(time.time() - began, 3)})


def write(row: dict) -> None:
    with open(STATE / "requests.jsonl", "a") as log:
        log.write(json.dumps(row) + "\n")


due: dict[str, float] = {}
while True:
    try:
        traffic = json.loads((STATE / "traffic.json").read_text())
    except (OSError, ValueError):  # not there yet, or half written
        traffic = {}
    now = time.time()
    due = {deployment: due.get(deployment, now) for deployment, rps in traffic.items() if rps}
    for deployment in due:
        while due[deployment] <= now:
            threading.Thread(target=ask, args=(deployment,), daemon=True).start()
            due[deployment] += random.expovariate(traffic[deployment])
    time.sleep(0.02)
