"""The users. Like real clients, they know only the shared address, the deployment's name and its key.

    python3 client.py                             follow traffic.json: requests per second of each deployment
    python3 client.py DEPLOYMENT COUNT HOLD_S     so many requests at once, each with an answer of HOLD_S seconds

The first one writes two lines to requests.jsonl for each request, one when it begins and one when it ends. The second
one prints the list of the results.
"""

import http.client
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STATE = Path("/state")
ADDRESS = "10.77.0.100"
PATHS = {"search-rerank": "/v1/rerank"}


def ask(deployment: str, **options: float) -> tuple[int | str, float | None]:
    """The status, `cut` for an answer without its end, or the error. And the seconds until the first part."""
    began, first, body = time.time(), None, b""
    request = json.dumps({"model": deployment, "prompt": "hello", "stream": True} | options)
    path, host = PATHS.get(deployment, "/v1/completions"), f"{deployment}.models.test"
    connection = http.client.HTTPConnection(ADDRESS, timeout=120)
    try:
        connection.request("POST", path, request, {"Host": host, "Authorization": f"Bearer {key(deployment)}"})
        answer = connection.getresponse()
        while part := answer.read1():
            first = first or time.time() - began
            body += part
        return answer.status if answer.status != 200 or b"[DONE]" in body else "cut", first
    except (OSError, http.client.HTTPException) as error:
        return "cut" if body else type(error).__name__, first
    finally:
        connection.close()


def key(deployment: str) -> str:
    """A deployment that left and came back has a new one."""
    while True:
        try:
            return json.loads((STATE / "files/keys.json").read_text()).get(deployment, ["none"])[0]
        except ValueError:  # half written
            time.sleep(0.01)


def ask_and_log(deployment: str) -> None:
    row = {"id": random.getrandbits(48), "at": round(time.time(), 2), "to": deployment}
    log(row | {"status": "no answer yet", "first_s": None})
    status, first = ask(deployment)
    log(row | {"status": status, "first_s": first and round(first, 3)})


def log(row: dict) -> None:
    with open(STATE / "requests.jsonl", "a") as file:
        file.write(json.dumps(row) + "\n")


def follow_traffic() -> None:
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
                threading.Thread(target=ask_and_log, args=(deployment,), daemon=True).start()
                due[deployment] += random.expovariate(traffic[deployment])
        time.sleep(0.02)


def burst(deployment: str, count: int, hold_s: float) -> list[int | str]:
    with ThreadPoolExecutor(count) as pool:
        answers = pool.map(lambda _: ask(deployment, hold_s=hold_s), range(count))
        return [status for status, _ in answers]


if sys.argv[1:]:
    print(json.dumps(burst(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))))
else:
    follow_traffic()
