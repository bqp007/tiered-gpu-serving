#!/usr/bin/env python3
"""Stands in for `vllm serve`: the same sleep calls, no model. Writes each change of state to events.log.

Files in FAKE_VLLM_DIR make it fail on purpose: <name>.fail_wake and <name>.hang_sleep.
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DIR = Path(os.environ["FAKE_VLLM_DIR"])
ARGS = sys.argv[1:]
NAME = ARGS[ARGS.index("--served-model-name") + 1]
PORT = int(ARGS[ARGS.index("--port") + 1])
SLEEP_CALLS = "--enable-sleep-mode" in ARGS and os.environ.get("VLLM_SERVER_DEV_MODE") == "1"
asleep = threading.Event()


def event(what: str) -> None:
    with open(DIR / "events.log", "a") as log:
        log.write(json.dumps({"member": NAME, "event": what, "pid": os.getpid()}) + "\n")


class Handler(BaseHTTPRequestHandler):
    def answer(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.answer(200, {})
        elif self.path == "/is_sleeping" and SLEEP_CALLS:
            self.answer(200, {"is_sleeping": asleep.is_set()})
        else:
            self.answer(404, {})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/sleep" and SLEEP_CALLS:
            if (DIR / f"{NAME}.hang_sleep").exists():
                time.sleep(3600)
            event("asleep")
            asleep.set()
            self.answer(200, {})
        elif self.path == "/wake_up" and SLEEP_CALLS:
            if (DIR / f"{NAME}.fail_wake").exists():
                self.answer(500, {})
                return
            if asleep.is_set():
                asleep.clear()
                event("awake")
            self.answer(200, {})
        elif self.path.startswith("/v1/"):
            event("request-while-asleep" if asleep.is_set() else "request")
            time.sleep(body.get("hold_s", 0))
            event("answer")
            self.answer(200, {"model": NAME})
        else:
            self.answer(404, {})

    def log_message(self, *_: object) -> None:
        pass


event("started")
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
