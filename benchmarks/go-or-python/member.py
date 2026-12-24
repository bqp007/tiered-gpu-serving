"""Runs one member of a sleep group for llama-swap, which calls it with `serve` and `sleep`.

serve: start vLLM, or wake it. Open --port only once vLLM is awake, and end when vLLM ends.
sleep: put vLLM to sleep and end `serve`. The vLLM process stays.

A vLLM that does not wake or sleep within --limit is killed, so that no GPU memory stays held. The
next request then starts it again.
"""

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

START_LIMIT_S = 600


class Vllm:
    def __init__(self, port: int, pid_file: Path, limit: float):
        self.port, self.pid_file, self.limit = port, pid_file, limit

    def call(self, method: str, path: str, timeout: float) -> bytes:
        """Raises OSError when vLLM does not answer in time or answers with an error."""
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method)
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.read()

    def alive(self) -> bool:
        if not self.pid_file.exists():
            return False
        pid = int(self.pid_file.read_text())
        try:
            os.waitpid(pid, os.WNOHANG)  # a dead child counts as alive until its parent has read its end
        except ChildProcessError:
            pass  # an earlier `serve` started it
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def start(self, command: list[str], log: str) -> None:
        """In its own session, so that it outlives this process and is killed with its workers.
        With its own log: llama-swap waits for everything that holds this process's output open."""
        with open(log, "ab") as output:
            process = subprocess.Popen(command, stdout=output, stderr=output, start_new_session=True)
        self.pid_file.write_text(str(process.pid))
        deadline = time.monotonic() + START_LIMIT_S
        while self.alive() and time.monotonic() < deadline:
            try:
                self.call("GET", "/health", timeout=5)
                return
            except OSError:
                time.sleep(0.2)
        self.kill()
        sys.exit("vLLM did not start")

    def set_sleeping(self, sleeping: bool) -> bool:
        """False when vLLM was killed instead."""
        try:
            self.call("POST", "/sleep?level=1" if sleeping else "/wake_up", timeout=self.limit)
            if json.loads(self.call("GET", "/is_sleeping", timeout=5))["is_sleeping"] is sleeping:
                return True
            error = "it reports the old state"
        except OSError as failure:
            error = str(failure)
        print(f"vLLM did not {'sleep' if sleeping else 'wake'}: {error}; killing it", flush=True)
        self.kill()
        return False

    def kill(self) -> None:
        while self.alive():
            os.killpg(int(self.pid_file.read_text()), signal.SIGKILL)
            time.sleep(0.05)


async def forward(port: int, vllm: Vllm) -> None:
    """Pass connections on unread, until vLLM ends."""

    async def pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()  # also when the client leaves: vLLM then stops generating

    async def connect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            vllm_reader, vllm_writer = await asyncio.open_connection("127.0.0.1", vllm.port)
        except OSError:
            writer.close()
            return
        await asyncio.gather(pump(reader, vllm_writer), pump(vllm_reader, writer))

    await asyncio.start_server(connect, "127.0.0.1", port)
    while vllm.alive():
        await asyncio.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("do", choices=["serve", "sleep"])
    parser.add_argument("--vllm-port", type=int, required=True)
    parser.add_argument("--pid-file", type=Path, required=True)
    parser.add_argument(
        "--limit", type=lambda text: float(text.rstrip("s")), required=True, help="seconds to sleep or to wake"
    )
    parser.add_argument("--port", type=int, help="serve: the port that llama-swap calls")
    parser.add_argument("--log", help="serve: where vLLM writes its output")
    parser.add_argument("--serve-pid", type=int, help="sleep: the `serve` process to end")
    parser.add_argument("command", nargs="*", help="serve: how to start vLLM")
    args = parser.parse_args()

    vllm = Vllm(args.vllm_port, args.pid_file, args.limit)
    if args.do == "sleep":
        vllm.set_sleeping(True)
        os.kill(args.serve_pid, signal.SIGTERM)
        return
    if not vllm.alive():
        vllm.start(args.command, args.log)
    elif not vllm.set_sleeping(False):
        sys.exit(1)
    asyncio.run(forward(args.port, vllm))
    sys.exit("vLLM ended")


main()
