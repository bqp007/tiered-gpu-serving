"""Measure real models on one GPU, inside the sleep-group image.

    python gpu_bench.py solo  OUT MODEL...     models alone: start, sleep, wake, memory, speed
    python gpu_bench.py group OUT              all models as one sleep group: traffic, wakes, failures
    python gpu_bench.py failures OUT           the same group, only the failures

Each result is a JSON file in OUT. Needs the packages of the image and this repository in PYTHONPATH.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import aiohttp
import psutil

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


def save(out: Path, name: str, data: object) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1))
    print(f"[{time.strftime('%H:%M:%S')}] saved {name}", flush=True)


def gpu(field: str) -> float:
    query = ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"]
    return float(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split("\n")[0])


def facts() -> dict:
    name = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split(" (")[0]
    version = subprocess.run(["vllm", "--version"], capture_output=True, text=True).stdout.strip().split("\n")[-1]
    return {"gpu": name, "vllm": version, "cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9)}


def ram_gb() -> float:
    """RAM in use on the whole host, without the page cache. Other tenants of a rented host change it too."""
    memory = psutil.virtual_memory()
    return (memory.total - memory.available) / 1e9


def body_for(name: str, model: Model, words: int = 400, tokens: int = 100) -> tuple[str, dict]:
    text = " ".join(random.choices(WORDS, k=words))
    if model.kind == "embeddings":
        return "/v1/embeddings", {"model": name, "input": text}
    if model.kind == "rerank":
        documents = [" ".join(random.choices(WORDS, k=60)) for _ in range(8)]
        return "/v1/rerank", {"model": name, "query": text[:100], "documents": documents}
    body = {"model": name, "prompt": text, "max_tokens": tokens, "ignore_eos": True, "temperature": 0, "stream": True}
    return "/v1/completions", body


async def ask(session: aiohttp.ClientSession, url: str, path: str, body: dict, headers: dict | None = None) -> dict:
    """Times in seconds. `first` is the first token of a stream, else the whole answer."""
    began, first, chunks = time.perf_counter(), None, 0
    try:
        async with session.post(url + path, json=body, headers=headers) as answer:
            async for chunk in answer.content.iter_any():
                first = first or time.perf_counter() - began
                chunks += chunk.count(b"data: {")
            return {"status": answer.status, "first": first, "total": time.perf_counter() - began, "tokens": chunks}
    except (aiohttp.ClientError, TimeoutError) as error:
        return {
            "status": 0,
            "error": repr(error)[:200],
            "first": None,
            "total": time.perf_counter() - began,
            "tokens": 0,
        }


def session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600), connector=aiohttp.TCPConnector(limit=0))


def quantiles(values: list[float]) -> dict:
    ordered = sorted(values)
    at = {f"p{q}": round(ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))], 4) for q in (50, 95, 99)}
    return at | {"count": len(ordered)} if ordered else {"count": 0}


async def closed_loop(
    url: str, name: str, model: Model, workers: int, seconds: float, headers: dict | None = None
) -> dict:
    """`workers` clients, each with one request at a time."""
    answers: list[dict] = []
    async with session() as s:
        end = time.perf_counter() + seconds

        async def worker() -> None:
            while time.perf_counter() < end:
                answers.append(await ask(s, url, *body_for(name, model), headers))

        began = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(workers)))
        took = time.perf_counter() - began
    good = [a for a in answers if a["status"] == 200]
    return {
        "workers": workers,
        "rps": round(len(good) / took, 2),
        "tokens_per_s": round(sum(a["tokens"] for a in good) / took),
        "first": quantiles([a["first"] for a in good]),
        "total": quantiles([a["total"] for a in good]),
        "errors": len(answers) - len(good),
    }


# --- Each model alone --------------------------------------------------------


def score_change(before: str, after: str) -> float:
    old, new = ({r["index"]: r["relevance_score"] for r in json.loads(text)} for text in (before, after))
    return max(abs(new[i] - old[i]) for i in old)


async def solo(out: Path, name: str) -> None:
    model, port = MODELS[name], 8001
    url, memory = f"http://127.0.0.1:{port}", gpu("memory.total") / 1024
    empty, empty_ram = gpu("memory.used") / 1024, ram_gb()
    command = [
        "vllm", "serve", model.repo, "--served-model-name", name, *model.flags, "--host", "127.0.0.1",
        "--port", str(port), "--enable-sleep-mode", "--gpu-memory-utilization", f"{model.cap_gb / memory:.4f}",
    ]  # fmt: skip
    result: dict = {"model": model.repo, "weights_gb": model.weights_gb, "cap_gb": model.cap_gb, **facts()}
    began = time.perf_counter()
    with open(out / f"{name}.log", "w") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=log, start_new_session=True, env=os.environ | {"VLLM_SERVER_DEV_MODE": "1"}
        )
    try:
        async with session() as s:
            while True:
                if server.poll() is not None or time.perf_counter() - began > 900:
                    raise RuntimeError((out / f"{name}.log").read_text()[-3000:])
                try:
                    async with s.get(f"{url}/health") as answer:
                        if answer.status == 200:
                            break
                except aiohttp.ClientError:
                    await asyncio.sleep(0.5)
            result["start_s"] = round(time.perf_counter() - began, 1)
            random.seed(1)
            path, body = body_for(name, model, tokens=32)
            still = body | ({"stream": False} if "stream" in body else {})
            for _ in range(3):
                await ask(s, url, path, body)

            async def answer_text() -> str:
                async with s.post(url + path, json=still) as answer:
                    data = await answer.json()
                return json.dumps(data.get("choices", [{}])[0].get("text") or data.get("data") or data.get("results"))

            before = await answer_text()
            result["same_answer_without_sleep"] = [await answer_text() == before for _ in range(6)]
            warm = [await ask(s, url, path, body) for _ in range(20)]
            result["awake"] = {
                "gpu_gb": round(gpu("memory.used") / 1024 - empty, 2),
                "ram_gb": round(ram_gb() - empty_ram, 2),
                "first": quantiles([a["first"] for a in warm]),
            }
            result["cycles"] = []
            for _ in range(6):
                cycle = {}
                t = time.perf_counter()
                async with s.post(f"{url}/sleep?level=1") as answer:
                    answer.raise_for_status()
                cycle["sleep_s"] = round(time.perf_counter() - t, 3)
                await asyncio.sleep(1)
                cycle["asleep_gpu_gb"] = round(gpu("memory.used") / 1024 - empty, 2)
                cycle["asleep_ram_gb"] = round(ram_gb() - empty_ram, 2)
                t = time.perf_counter()
                async with s.post(f"{url}/wake_up") as answer:
                    answer.raise_for_status()
                cycle["wake_s"] = round(time.perf_counter() - t, 3)
                cycle["first_after_wake_s"] = round((await ask(s, url, path, body))["first"], 3)
                after = await answer_text()
                cycle["same_answer"] = after == before
                if model.kind == "rerank":
                    cycle["largest_score_change"] = score_change(before, after)
                result["cycles"].append(cycle)
        result["speed"] = [await closed_loop(url, name, model, n, 12) for n in (1, 8, 32)]
    except Exception as error:  # one model that fails must not cost the others their run
        result["error"] = repr(error)[-3000:]
    finally:
        with contextlib.suppress(ProcessLookupError):  # it did not start
            os.killpg(server.pid, signal.SIGKILL)
        server.wait()
        while gpu("memory.used") / 1024 > empty + 0.5:
            await asyncio.sleep(0.5)
    save(out, f"solo-{name}", result)


# --- All models as one sleep group -------------------------------------------


class Group:
    """The files of `tgs sleep-group`, run as the container runs them."""

    def __init__(self, out: Path):
        from tiered_gpu_serving import sleepgroup
        from tiered_gpu_serving.settings import SleepGroup, WarmUp, load_company, load_deployments

        self.out, examples = out, Path(sleepgroup.__file__).parents[2] / "config"
        company = load_company(examples / "company.example.yaml")
        base = load_deployments(examples / "deployments.example.yaml", company)["chat-small"]
        records = {}
        for name, model in MODELS.items():
            path, body = body_for(name, model, tokens=1)
            body = {k: v for k, v in body.items() if k not in ("model", "stream")}
            records[name] = replace(
                base, name=name, model=model.repo, weights_gb=model.weights_gb,
                serving_flags=model.flags, warm_up=WarmUp(path, body),
            )  # fmt: skip
        settings = SleepGroup(
            "bench", "gpu-c", 3, 160.0, 8100, 8101, "unused", {n: m.cap_gb for n, m in MODELS.items()}
        )
        folder = Path("/etc/llama-swap")
        sleepgroup.write_group(company, records, settings, Path("/tmp/group"))
        folder.mkdir(exist_ok=True)
        for file in Path("/tmp/group/bench/machine").iterdir():
            # Here, another process than start.py is the first one of the container.
            text = file.read_text().replace(sleepgroup.CONTAINER_LOG, str(out / "vllm.log"))
            (folder / file.name).write_text(text)
        Path(sleepgroup.PID_DIR).mkdir(exist_ok=True)
        self.pids = Path(sleepgroup.PID_DIR)
        self.ports = {name: sleepgroup.FIRST_MEMBER_PORT + i for i, name in enumerate(MODELS)}
        self.keys = {r["model"]: r["key"] for r in json.loads((folder / "warm-up.json").read_text())}
        self.url = "http://127.0.0.1:8080"
        self.log = out / "group.log"
        with open(self.log, "w") as log:
            environment = os.environ | {"VLLM_SERVER_DEV_MODE": "1", "PYTHONUNBUFFERED": "1"}
            self.process = subprocess.Popen(["python3", "/start.py"], stdout=log, stderr=log, env=environment)

    def wait_until_warm(self) -> list[str]:
        while True:
            lines = [line for line in self.log.read_text().splitlines() if line.startswith("warm-up ")]
            if len(lines) == len(MODELS):
                return lines
            if self.process.poll() is not None:
                raise RuntimeError(self.log.read_text()[-3000:])
            time.sleep(1)

    def headers(self, name: str) -> dict:
        return {"Authorization": f"Bearer {self.keys[name]}"}

    def vllm_pid(self, name: str) -> int:
        return int((self.pids / f"{name}.pid").read_text().split()[0])

    def process_ram_gb(self, name: str) -> list[float]:
        """Resident memory of vLLM and its engine processes: all of it, and without the pages they share with others."""
        server = psutil.Process(self.vllm_pid(name))
        memory = [process.memory_info() for process in [server, *server.children(recursive=True)]]
        return [round(sum(m.rss for m in memory) / 1e9, 2), round(sum(m.rss - m.shared for m in memory) / 1e9, 2)]

    async def asleep(self, s: aiohttp.ClientSession, name: str) -> bool | None:
        """None: it does not run, or its engine died."""
        try:
            async with s.get(f"http://127.0.0.1:{self.ports[name]}/is_sleeping") as answer:
                return (await answer.json()).get("is_sleeping")  # an error answer has none
        except aiohttp.ClientError:
            return None

    async def ask(self, s: aiohttp.ClientSession, name: str, **size: int) -> dict:
        state = await self.asleep(s, name)
        answer = await ask(s, self.url, *body_for(name, MODELS[name], **size), self.headers(name))
        return answer | {"name": name, "asleep_before": state}


async def overhead(group: Group) -> dict:
    """The same requests straight to vLLM and through llama-swap and the member program, in turns."""
    name, model = "chat-600m", MODELS["chat-600m"]
    times: dict[str, list[dict]] = {"direct": [], "group": []}
    async with session() as s:
        await group.ask(s, name)
        for _ in range(150):
            for way in times:
                url = group.url if way == "group" else f"http://127.0.0.1:{group.ports[name]}"
                headers = group.headers(name) if way == "group" else None
                times[way].append(await ask(s, url, *body_for(name, model, tokens=32), headers))
    return {
        way: {k: quantiles([a[k] for a in answers if a["status"] == 200]) for k in ("first", "total")}
        for way, answers in times.items()
    }


async def turns(group: Group) -> list[dict]:
    """One request at a time to a random member: what a client waits when its model sleeps."""
    answers = []
    async with session() as s:
        for name in random.Random(7).choices(list(MODELS), k=90):
            answers.append(await group.ask(s, name, tokens=1))
    return answers


def schedule(seconds: int, activity: float, seed: int) -> list[tuple[float, str]]:
    """Poisson requests in active phases. `activity` multiplies the share of active time."""
    dice, requests = random.Random(seed), []
    for name, m in MODELS.items():
        share = min(0.9, m.share * activity)
        t = dice.uniform(0, 60 / share)
        while t < seconds:
            phase_end = t + dice.uniform(45, 180)
            burst = dice.uniform(t, phase_end)  # 10 s at the rate of its peak minute
            while t < min(phase_end, seconds):
                requests.append((t, name))
                t += dice.expovariate(m.burst if burst <= t < burst + 10 else m.rps)
            t += dice.expovariate(share / (112 * (1 - share)))
    return sorted(requests)


async def traffic(group: Group, seconds: int, activity: float) -> dict:
    answers, awake, gpu_memory, gpu_use = [], [], [], []
    plan = schedule(seconds, activity, seed=11)
    async with session() as s:
        began = time.perf_counter()

        async def one(at: float, name: str) -> None:
            await asyncio.sleep(max(0, began + at - time.perf_counter()))
            answers.append(await group.ask(s, name) | {"at": round(at, 2)})

        async def watch() -> None:
            while time.perf_counter() < began + seconds:
                states = await asyncio.gather(*(group.asleep(s, name) for name in MODELS))
                names = [name for name, asleep in zip(MODELS, states, strict=True) if asleep is False]
                awake.append([round(time.perf_counter() - began, 1), names])
                gpu_memory.append(round(await asyncio.to_thread(gpu, "memory.used") / 1024, 1))
                gpu_use.append(await asyncio.to_thread(gpu, "utilization.gpu"))
                await asyncio.sleep(2)

        await asyncio.gather(watch(), *(one(*request) for request in plan))
    watched = {"awake": awake, "gpu_gb": gpu_memory, "gpu_percent": gpu_use}
    return {"seconds": seconds, "activity": activity, "answers": answers} | watched


async def neighbours(group: Group) -> dict:
    """The speed of one awake model alone, and while another awake one works on the same GPU."""
    name, model = "chat-4b", MODELS["chat-4b"]
    result = {"alone": await closed_loop(group.url, name, model, 4, 15, group.headers(name))}
    for other, workers in (("embedding", 4), ("chat-600m", 8), ("chat-26b", 8)):
        load = asyncio.create_task(closed_loop(group.url, other, MODELS[other], workers, 40, group.headers(other)))
        await asyncio.sleep(20)
        result[f"with {other}"] = await closed_loop(group.url, name, model, 4, 15, group.headers(name))
        result[f"{other} beside it"] = await load
    return result


async def failures(group: Group) -> dict:
    """What a client sees, and how long the member needs until it answers again."""
    result = {}
    async with session() as s:

        async def until_good(name: str) -> dict:
            began, tries = time.perf_counter(), []
            while time.perf_counter() - began < 300:
                answer = await group.ask(s, name, tokens=1)
                tries.append({"status": answer["status"], "s": round(answer["total"], 2)})
                if answer["status"] == 200:
                    break
                await asyncio.sleep(1)
            return {"recovered_s": round(time.perf_counter() - began, 1), "tries": tries}

        def engine(name: str) -> psutil.Process:
            children = psutil.Process(group.vllm_pid(name)).children(recursive=True)
            return next(p for p in children if "Engine" in p.name() or "Engine" in " ".join(p.cmdline()))

        for case, act in {
            "front process killed": lambda n: os.kill(group.vllm_pid(n), signal.SIGKILL),
            "engine process killed": lambda n: engine(n).kill(),
        }.items():
            await group.ask(s, "chat-600m", tokens=1)
            act("chat-600m")
            await asyncio.sleep(3)
            result[case] = await until_good("chat-600m")
        await group.ask(s, "chat-600m", tokens=1)
        frozen = engine("chat-600m")
        frozen.suspend()  # it hangs: neither answers nor sleeps
        held = await asyncio.gather(
            *(group.ask(s, n, tokens=1) for n in ("chat-26b", "chat-2b", "chat-4b", "chat-35b"))
        )
        result["engine frozen, others need room"] = [{k: a[k] for k in ("name", "status", "total")} for a in held]
        killed = not frozen.is_running() or frozen.status() == psutil.STATUS_ZOMBIE
        result["engine frozen, killed"] = killed
        if not killed:
            frozen.resume()
        result["engine frozen"] = await until_good("chat-600m")
    result["gpu_gb_after"] = round(gpu("memory.used") / 1024, 1)
    return result


async def only_failures(out: Path) -> None:
    group = Group(out)
    save(out, "group-start", {"warm_up": await asyncio.to_thread(group.wait_until_warm)})
    save(out, "group-failures", await failures(group))
    group.process.terminate()


async def whole_group(out: Path) -> None:
    result: dict = facts()
    began, empty_ram = time.perf_counter(), ram_gb()
    group = Group(out)
    result["warm_up"] = await asyncio.to_thread(group.wait_until_warm)
    result["all_started_s"] = round(time.perf_counter() - began)
    result["ram_gb"] = round(ram_gb() - empty_ram, 1)
    save(out, "group-start", result)  # it names a member that did not start: the next line stops the run then
    result["process_ram_gb"] = {name: group.process_ram_gb(name) for name in MODELS}
    save(out, "group-start", result)
    save(out, "group-overhead", await overhead(group))
    save(out, "group-turns", await turns(group))
    save(out, "group-neighbours", await neighbours(group))
    save(out, "group-traffic", await traffic(group, 1500, activity=1))
    save(out, "group-traffic-busy", await traffic(group, 900, activity=3))
    async with session() as s, s.get("http://127.0.0.1:9100/metrics") as page:
        (out / "metrics.txt").write_text(await page.text())
    save(out, "group-failures", await failures(group))
    group.process.terminate()


if __name__ == "__main__":
    what, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    if what == "group":
        asyncio.run(whole_group(folder))
    if what == "failures":
        asyncio.run(only_failures(folder))
    for one_model in sys.argv[3:]:
        asyncio.run(solo(folder, one_model))
