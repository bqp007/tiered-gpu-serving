"""What the measurements share: the models, a client, a vLLM server, facts about the GPU, and the files of the results.

Needs the packages of the image of machines/gpu/Dockerfile.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import psutil
from summary import percentile

WORDS = "the card runs a model for each team and most of them wait for work while memory stays full".split()
RERANKER = json.dumps(
    {
        "architectures": ["Qwen3ForSequenceClassification"],
        "classifier_from_token": ["no", "yes"],
        "is_original_qwen3_reranker": True,
    }
)


@dataclass(frozen=True)
class Model:
    """`share`, `rps` and `burst` are chosen, not measured: a deployment that few people use. It is active for
    `share` of the time, at `rps` requests per second, with 10 seconds at `burst` in each active phase."""

    repo: str
    weights_gb: float
    cap_gb: float
    share: float
    rps: float
    burst: float
    kind: str = "completions"
    flags: tuple[str, ...] = ("--max-model-len", "8192")


POOLING = ("--runner", "pooling", "--max-model-len", "4096")
# A hybrid model keeps a state for each parallel request. The default on an H100, 1024, does not fit its memory limit.
HYBRID = ("--max-model-len", "8192", "--max-num-seqs", "256")
MODELS = {
    "embedding": Model("Qwen/Qwen3-Embedding-0.6B", 1.2, 5, 0.2, 1.0, 30, "embeddings", POOLING),
    "reranker": Model(
        "Qwen/Qwen3-Reranker-0.6B", 1.2, 5, 0.05, 0.1, 1, "rerank", (*POOLING, "--hf-overrides", RERANKER)
    ),
    "chat-600m": Model("Qwen/Qwen3-0.6B", 1.5, 6, 0.05, 0.5, 8),
    "chat-2b": Model("Qwen/Qwen3.5-2B", 4.5, 14, 0.1, 0.5, 20),
    "chat-4b": Model("Qwen/Qwen3-4B-Instruct-2507", 8.0, 18, 0.3, 0.5, 10),
    "chat-26b": Model("RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic", 28.6, 38, 0.1, 0.3, 4),
    "chat-35b": Model("Qwen/Qwen3.6-35B-A3B-FP8", 37.5, 48, 0.1, 0.3, 3, flags=HYBRID),
}


# --- The client --------------------------------------------------------------


def session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600), connector=aiohttp.TCPConnector(limit=0))


def request_for(name: str, tokens: int = 100) -> tuple[str, dict]:
    """The path and the body of a request with 400 words."""
    text = " ".join(random.choices(WORDS, k=400))
    kind = MODELS[name].kind
    if kind == "embeddings":
        return "/v1/embeddings", {"model": name, "input": text}
    if kind == "rerank":
        documents = [" ".join(random.choices(WORDS, k=60)) for _ in range(8)]
        return "/v1/rerank", {"model": name, "query": text[:100], "documents": documents}
    body = {"model": name, "prompt": text, "max_tokens": tokens, "ignore_eos": True, "temperature": 0, "stream": True}
    return "/v1/completions", body


async def ask(s: aiohttp.ClientSession, url: str, path: str, body: dict, headers: dict | None = None) -> dict:
    """Times in seconds. `first` is the first token of a stream, else the whole answer. `gap` is the longest time
    between two parts of the stream."""
    began, first, chunks, failed = time.perf_counter(), None, 0, False
    last = gap = 0.0
    try:
        async with s.post(url + path, json=body, headers=headers) as answer:
            async for chunk in answer.content.iter_any():
                now = time.perf_counter() - began
                first, last, gap = first or now, now, max(gap, now - last if first else 0)
                chunks += chunk.count(b"data: {")
                failed = failed or b'data: {"error"' in chunk  # vLLM's engine died after the first token
            status = 0 if failed else answer.status
            total = time.perf_counter() - began
            return {"status": status, "first": first, "gap": round(gap, 3), "total": total, "tokens": chunks}
    except (aiohttp.ClientError, TimeoutError) as error:
        total = time.perf_counter() - began
        return {"status": 0, "error": repr(error)[:200], "first": first, "total": total, "tokens": 0}


# --- The server --------------------------------------------------------------


class Vllm:
    """One vLLM server with sleep mode, on the first GPU."""

    def __init__(self, s: aiohttp.ClientSession, out: Path, name: str, repo: str, port: int, *flags: str):
        self.session, self.name, self.url, self.log = s, name, f"http://127.0.0.1:{port}", out / f"{name}.log"
        command = [
            "vllm", "serve", repo, "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port),
            "--enable-sleep-mode", *flags,
        ]  # fmt: skip
        env = os.environ | {"VLLM_SERVER_DEV_MODE": "1"}
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=log, env=env, start_new_session=True)

    async def until_healthy(self, limit_s: float = 1800) -> None:
        began = time.perf_counter()
        while not await self._healthy():
            if self.process.poll() is not None or time.perf_counter() - began > limit_s:
                raise RuntimeError(self.log.read_text()[-3000:])
            await asyncio.sleep(0.5)

    async def _healthy(self) -> bool:
        try:
            async with self.session.get(f"{self.url}/health") as answer:
                return answer.status == 200
        except aiohttp.ClientError:
            return False

    async def post(self, path: str) -> float:
        """The seconds that a sleep or a wake takes."""
        began = time.perf_counter()
        async with self.session.post(self.url + path) as answer:
            answer.raise_for_status()
        return round(time.perf_counter() - began, 3)

    def stop(self) -> None:
        with contextlib.suppress(ProcessLookupError):  # it did not start
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()


# --- Facts about the machine -------------------------------------------------


def gpu_gb(field: str) -> float:
    """The `used` or the `total` memory of the first GPU."""
    query = ["nvidia-smi", f"--query-gpu=memory.{field}", "--format=csv,noheader,nounits"]
    return float(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split("\n")[0]) / 1024


def ram_gb() -> float:
    """RAM in use on the whole host, without the page cache. Other tenants of a rented host change it too."""
    memory = psutil.virtual_memory()
    return (memory.total - memory.available) / 1e9


def vllm_version() -> str:
    return subprocess.run(["vllm", "--version"], capture_output=True, text=True).stdout.strip().split("\n")[-1]


def facts() -> dict:
    name = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split(" (")[0]
    ram = round(psutil.virtual_memory().total / 1e9)
    return {"gpu": name, "vllm": vllm_version(), "cpus": os.cpu_count(), "ram_gb": ram}


# --- The results -------------------------------------------------------------


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    found = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95), "slowest": max(values)}
    return {name: round(value, 4) for name, value in found.items()} | {"count": len(values)}


def save(out: Path, file: str, part: str, data: object) -> None:
    """One file for all runs with the same OUT, with a part for each measurement and a line for each answer."""
    path = out / f"{file}.json"
    found = json.loads(path.read_text()) if path.exists() else {}
    text = json.dumps(found | {part: data}, indent=1)
    path.write_text(re.sub(r"[{\[][^{}\[\]]+[}\]]", lambda row: re.sub(r"\n\s*", " ", row[0]), text))
    print(f"[{time.strftime('%H:%M:%S')}] saved {part} in {path.name}", flush=True)
