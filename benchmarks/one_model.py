"""How fast does a model wake, and what does it hold while it sleeps? Each model runs alone on the first GPU.

    python one_model.py OUT MODEL...

Writes OUT/one_model.json. The models are in common.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from collections.abc import Callable
from pathlib import Path

from common import MODELS, Vllm, ask, facts, gpu_gb, percentiles, ram_gb, request_for, save, session


async def measure(out: Path, name: str) -> dict:
    model, total = MODELS[name], gpu_gb("total")
    empty, empty_ram = gpu_gb("used"), ram_gb()

    def held() -> tuple[float, float]:
        return round(gpu_gb("used") - empty, 2), round(ram_gb() - empty_ram, 2)

    result: dict = {"model": model.repo, "weights_gb": model.weights_gb, "cap_gb": model.cap_gb, **facts()}
    async with session() as s:
        began = time.perf_counter()
        share = f"{model.cap_gb / total:.4f}"
        server = Vllm(s, out, name, model.repo, 8001, "--gpu-memory-utilization", share, *model.flags)
        try:
            await server.until_healthy()
            result["start_s"] = round(time.perf_counter() - began, 1)
            await sleep_and_wake(server, held, result)
            result["speed"] = [await closed_loop(server, workers, seconds=12) for workers in (1, 8, 32)]
        except Exception as error:  # one model that fails must not cost the others their run
            result["error"] = repr(error)[-3000:]
        finally:
            server.stop()
            while gpu_gb("used") > empty + 0.5:
                await asyncio.sleep(0.5)
    return result


async def sleep_and_wake(server: Vllm, held: Callable[[], tuple[float, float]], result: dict) -> None:
    """Six times, with the same request before and after. `held` gives the memory in use on the GPU and in RAM."""
    random.seed(1)
    path, body = request_for(server.name, tokens=32)

    async def ask_again() -> float:
        return (await ask(server.session, server.url, path, body))["first"]

    async def answer_text() -> str:
        whole = body | ({"stream": False} if "stream" in body else {})
        async with server.session.post(server.url + path, json=whole) as answer:
            data = await answer.json()
        return json.dumps(data.get("choices", [{}])[0].get("text") or data.get("data") or data.get("results"))

    for _ in range(3):
        await ask_again()
    before = await answer_text()
    result["same_answer_without_sleep"] = [await answer_text() == before for _ in range(6)]
    warm = [await ask_again() for _ in range(20)]
    on_gpu, in_ram = held()
    result["awake"] = {"gpu_gb": on_gpu, "ram_gb": in_ram, "first": percentiles(warm)}
    result["cycles"] = []
    for _ in range(6):
        cycle: dict = {"sleep_s": await server.post("/sleep?level=1")}
        await asyncio.sleep(1)
        cycle["asleep_gpu_gb"], cycle["asleep_ram_gb"] = held()
        cycle["wake_s"] = await server.post("/wake_up")
        cycle["first_after_wake_s"] = round(await ask_again(), 3)
        after = await answer_text()
        cycle["same_answer"] = after == before
        if path == "/v1/rerank":
            cycle["largest_score_change"] = score_change(before, after)
        result["cycles"].append(cycle)


def score_change(before: str, after: str) -> float:
    old, new = ({r["index"]: r["relevance_score"] for r in json.loads(text)} for text in (before, after))
    return max(abs(new[i] - old[i]) for i in old)


async def closed_loop(server: Vllm, workers: int, seconds: float) -> dict:
    """Each worker has one request at a time."""
    answers: list[dict] = []
    async with session() as s:
        began = time.perf_counter()

        async def worker() -> None:
            while time.perf_counter() < began + seconds:
                answers.append(await ask(s, server.url, *request_for(server.name)))

        await asyncio.gather(*(worker() for _ in range(workers)))
        took = time.perf_counter() - began
    good = [a for a in answers if a["status"] == 200]
    return {
        "workers": workers,
        "rps": round(len(good) / took, 2),
        "tokens_per_s": round(sum(a["tokens"] for a in good) / took),
        "first": percentiles([a["first"] for a in good]),
        "total": percentiles([a["total"] for a in good]),
        "errors": len(answers) - len(good),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for one in args.models:
        save(args.out, "one_model", one, asyncio.run(measure(args.out, one)))
