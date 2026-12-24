"""Measure real models on real GPUs, inside the image of machines/gpu/Dockerfile.

    python gpu_bench.py solo    OUT MODEL...   each model alone on the first GPU: start, sleep, wake, memory, speed
    python gpu_bench.py groups  OUT MODEL...   two sleep groups behind Traefik, one per GPU: faults, then traffic
    python gpu_bench.py crowded OUT MODEL...   the same with one group lost and every model busy all the time

With one GPU, each group gets half of it. The results go to OUT/solo.json and OUT/groups.json. Needs the packages of the
image, and `control/` in PYTHONPATH.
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
import sys
import time
from collections import Counter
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


def save(out: Path, file: str, part: str, data: object) -> None:
    """One file for all runs with the same OUT, with a part for each measurement and a line for each answer."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{file}.json"
    found = json.loads(path.read_text()) if path.exists() else {}
    text = json.dumps(found | {part: data}, indent=1)
    path.write_text(re.sub(r"[{\[][^{}\[\]]+[}\]]", lambda row: re.sub(r"\n\s*", " ", row[0]), text))
    print(f"[{time.strftime('%H:%M:%S')}] saved {part} in {path.name}", flush=True)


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
    """Times in seconds. `first` is the first token of a stream, else the whole answer. `gap` is the longest time
    between two parts of the stream."""
    began, first, chunks, failed = time.perf_counter(), None, 0, False
    last = gap = 0.0
    try:
        async with session.post(url + path, json=body, headers=headers) as answer:
            async for chunk in answer.content.iter_any():
                now = time.perf_counter() - began
                first, last, gap = first or now, now, max(gap, now - last if first else 0)
                chunks += chunk.count(b"data: {")
                failed = failed or b'data: {"error"' in chunk  # vLLM's engine died after the first token
            status = 0 if failed else answer.status
            total = time.perf_counter() - began
            return {"status": status, "first": first, "gap": round(gap, 3), "total": total, "tokens": chunks}
    except (aiohttp.ClientError, TimeoutError) as error:
        return {
            "status": 0,
            "error": repr(error)[:200],
            "first": first,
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
    save(out, "solo", name, result)


# --- Two sleep groups that hold each other's second copies --------------------

MAIN_IN_ONE = ("chat-35b", "chat-4b")  # the other models have their main copy in group "two"
COPY_SPEED = """
import time, torch
here = torch.empty(8 * 10**9, dtype=torch.uint8).pin_memory()
there = here.cuda()
began = time.time()
there.copy_(here)
torch.cuda.synchronize()
print(8 / (time.time() - began))
"""


class Machine:
    """One sleep group on its GPU, as its container runs it."""

    def __init__(self, settings: Path, gpu_index: int, port: int, log: Path):
        self.settings, self.gpu, self.address, self.log = settings, gpu_index, f"127.0.0.1:{port}", log
        self.start()

    def start(self) -> None:
        # tini does what `init: true` does in the compose file: it reaps the engine processes.
        command = ["tini", "-s", "--", "tgs-gpu", "-settings", str(self.settings), "-listen", self.address]
        env = os.environ | {"VLLM_SERVER_DEV_MODE": "1", "CUDA_VISIBLE_DEVICES": str(self.gpu)}
        with open(self.log, "a") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=log, env=env, start_new_session=True)

    def lose(self) -> None:
        """All of its processes end at once."""
        for process in [*psutil.Process(self.process.pid).children(recursive=True), self.process]:
            with contextlib.suppress(psutil.NoSuchProcess, ProcessLookupError):
                process.kill()
        self.process.wait()

    async def metrics(self, s: aiohttp.ClientSession) -> str:
        try:
            async with s.get(f"http://{self.address}/metrics") as page:
                return await page.text()
        except aiohttp.ClientError:
            return ""

    async def states(self, s: aiohttp.ClientSession) -> dict[str, str]:
        page = await self.metrics(s)
        return dict(re.findall(r'^tgs_gpu_state\{model_name="(.*)",state="(.*)"\}', page, re.MULTILINE))

    async def count(self, s: aiohttp.ClientSession, metric: str) -> Counter:
        found = re.findall(rf'^tgs_gpu_{metric}\{{model_name="(.*)"\}} (\d+)', await self.metrics(s), re.MULTILINE)
        return Counter({name: int(value) for name, value in found})

    async def until_ready(self, s: aiohttp.ClientSession, name: str, ready: bool, limit_s: float) -> float:
        """What Traefik asks every second: can this copy answer?"""
        began = time.perf_counter()
        while True:
            async with s.get(f"http://{self.address}/health/{name}") as answer:
                if (answer.status == 200) == ready:
                    return round(time.perf_counter() - began, 1)
            if time.perf_counter() - began > limit_s:
                raise RuntimeError(f"{name}: not ready={ready} in {limit_s} s\n{self.log.read_text()[-3000:]}")
            await asyncio.sleep(0.2)

    async def until_loaded(self, s: aiohttp.ClientSession, names: list[str], limit_s: float = 1800) -> float:
        began = time.perf_counter()
        while True:
            states = await self.states(s)
            if all(states.get(name, "off") not in ("off", "loading") for name in names):
                return round(time.perf_counter() - began, 1)
            if self.process.poll() is not None or time.perf_counter() - began > limit_s:
                raise RuntimeError(f"{states}\n{self.log.read_text()[-3000:]}")
            await asyncio.sleep(0.5)

    def vllm(self, name: str) -> psutil.Process:
        for process in psutil.Process(self.process.pid).children(recursive=True):
            with contextlib.suppress(psutil.Error):
                words = process.cmdline()
                if "--port" in words and name in words[words.index("--served-model-name") + 1 :][:1]:
                    return process
        raise RuntimeError(f"no server of {name}")

    def engine(self, name: str) -> psutil.Process:
        children = self.vllm(name).children(recursive=True)
        return next(p for p in children if "Engine" in p.name() or "Engine" in " ".join(p.cmdline()))


class Fleet:
    """The files of `tgs files` for two sleep groups, and one Traefik with the settings of machines/router."""

    def __init__(self, out: Path, names: list[str], members: int):
        from tgs import settings as tgs
        from tgs.files import write_files

        self.out, self.files, self.write_files = out, Path("/tmp/files"), write_files
        gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
        memory_gb = 80
        for_other_group = 0 if gpus > 1 else memory_gb / 2  # two groups on one GPU: half of it each
        self.company = tgs.Company(
            prometheus=tgs.Prometheus("", tgs.Queries("", "", "", "")),
            gpu_types={"gpu": tgs.GpuType(memory_gb)},
            machines={"here": tgs.Machine("127.0.0.1", "gpu", 2)},
            router=tgs.Router("models.internal", (tgs.RouterInstance("router", ""),)),
            sleep_groups={"one": tgs.SleepGroup("here", 0, 512), "two": tgs.SleepGroup("here", 1, 512)},
            placement=tgs.Placement(sleeping_memory_gb=2 + for_other_group / members),
        )
        self.records = {}
        for name, model in MODELS.items():
            path, body = body_for(name, model, tokens=1)
            body = {k: v for k, v in body.items() if k not in ("model", "stream")}
            self.records[name] = tgs.Deployment(
                name=name, team="benchmark", model=model.repo, engine="vllm", gpu_type="gpu", tier="sleep_group",
                weights_gb=model.weights_gb, awake_memory_gb=model.cap_gb,
                serving_flags=model.flags, warm_up=tgs.WarmUp(path, body),
            )  # fmt: skip
        self.write(names)
        routes = Path("/etc/traefik/routes")
        routes.parent.mkdir(exist_ok=True)
        routes.symlink_to(self.files / "router/routes")
        with open(out / "traefik.log", "w") as log:
            settings = "--configFile=/repo/machines/router/traefik.yaml"
            router = subprocess.Popen(["traefik", settings], stdout=log, stderr=log)
        time.sleep(5)
        if router.poll() is not None:
            raise RuntimeError((out / "traefik.log").read_text()[-3000:])
        groups = self.files / "127.0.0.1/sleep-groups"
        self.one = Machine(groups / "one/tgs-gpu.json", 0, self.company.port("0"), out / "one.log")
        self.two = Machine(groups / "two/tgs-gpu.json", gpus - 1, self.company.port("1"), out / "two.log")

    def write(self, in_one: list[str], in_two: list[str] | None = None) -> None:
        members = {"one": in_one, "two": in_one if in_two is None else in_two}
        records = {}
        for name in in_one:
            order = ("one", "two") if name in MAIN_IN_ONE else ("two", "one")  # the main copy first
            records[name] = replace(self.records[name], sleep_groups=tuple(g for g in order if name in members[g]))
        self.write_files(self.company, records, self.files)

    def main(self, name: str) -> Machine:
        return self.one if name in MAIN_IN_ONE else self.two

    async def ask(self, s: aiohttp.ClientSession, name: str, **size: int) -> dict:
        at = time.time()
        host = {"Host": f"{name}.{self.company.router.domain}"}
        answer = await ask(s, "http://127.0.0.1:80", *body_for(name, MODELS[name], **size), host)
        return {"at": round(at, 2), "name": name} | answer

    async def until_answered(self, s: aiohttp.ClientSession, name: str) -> dict:
        """Traefik has to see the new route, and that the copy is ready."""
        for _ in range(60):
            if (answer := await self.ask(s, name, tokens=20))["status"] == 200:
                return answer
            await asyncio.sleep(1)
        raise RuntimeError(f"no answer through the router: {answer}")


@contextlib.asynccontextmanager
async def steady(fleet: Fleet, s: aiohttp.ClientSession, rps: dict[str, float]):
    """Short requests at a fixed rate for each name. The list has all answers when the block has ended."""
    answers, running = [], []

    async def one(name: str) -> None:
        answers.append(await fleet.ask(s, name, tokens=20))

    async def client(name: str) -> None:
        while True:
            running.append(asyncio.create_task(one(name)))
            await asyncio.sleep(1 / rps[name])

    clients = [asyncio.create_task(client(name)) for name in rps]
    try:
        yield answers
    finally:
        for task in clients:
            task.cancel()
    await asyncio.gather(*running)


def pause(engine: psutil.Process, seconds: float) -> None:
    engine.suspend()
    asyncio.get_running_loop().call_later(seconds, engine.resume)


async def faults(fleet: Fleet, s: aiohttp.ClientSession) -> None:
    """Each fault hits the main copy of a deployment with two requests per second. Another one has traffic too."""
    small, other = "chat-600m", "chat-4b"
    cases = {
        "server killed": (small, lambda m: m.vllm(small).kill()),
        "engine killed": (other, lambda m: m.engine(other).kill()),
        "engine frozen": (small, lambda m: m.engine(small).suspend()),
        "engine frozen for 7 s": (small, lambda m: pause(m.engine(small), 7)),
    }
    result = {}
    for case, (name, act) in cases.items():
        machine, beside = fleet.main(name), other if name == small else small
        second = fleet.two if machine is fleet.one else fleet.one
        async with steady(fleet, s, {name: 2, beside: 1}) as answers:
            await asyncio.sleep(10)
            before = await second.count(s, "wait_seconds_count")
            act(machine)
            at = time.time()
            found_s = await machine.until_ready(s, name, False, limit_s=60)
            back_s = await machine.until_ready(s, name, True, limit_s=1800)
            await asyncio.sleep(10)
        by_second = (await second.count(s, "wait_seconds_count") - before)[name]
        result[case] = {
            "name": name, "at": round(at, 2), "found_s": found_s, "back_s": back_s,
            "answered_by_second_copy": by_second, "answers": answers,
        }  # fmt: skip
        save(fleet.out, "groups", "faults", result)


async def join(fleet: Fleet, s: aiohttp.ClientSession, names: list[str], new: str) -> dict:
    """A deployment joins both groups, one after the other, while the others have traffic."""
    began = time.time()
    async with steady(fleet, s, {name: 0.5 for name in names if name != new}) as answers:
        old = [name for name in names if name != new]
        fleet.write(names, old)
        in_one = await fleet.one.until_loaded(s, [new])
        fleet.write(names)
        in_two = await fleet.two.until_loaded(s, [new])
        first = await fleet.until_answered(s, new)
    return {"new": new, "at": began, "loaded_s": [in_one, in_two], "first": first, "answers": answers}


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


async def traffic(fleet: Fleet, s: aiohttp.ClientSession, names: list[str], plan: list, seconds: int) -> dict:
    """The first `seconds` of the plan, from its first request on."""
    begin, answers, awake = plan[0][0], [], []
    machines = (fleet.one, fleet.two)
    pauses = [await machine.count(s, "pauses_total") for machine in machines]
    began = time.perf_counter()

    async def one(at: float, name: str) -> None:
        await asyncio.sleep(max(0, began + at - time.perf_counter()))
        answers.append(await fleet.ask(s, name) | {"at": round(at, 2)})

    async def watch() -> None:
        while (now := time.perf_counter() - began) < seconds:
            states = [await machine.states(s) for machine in machines]
            awake.append([round(now, 1), *([n for n, state in group.items() if state == "awake"] for group in states)])
            await asyncio.sleep(1)

    await asyncio.gather(
        watch(), *(one(at - begin, name) for at, name in plan if at < begin + seconds and name in names)
    )
    pauses = [await machine.count(s, "pauses_total") - before for machine, before in zip(machines, pauses, strict=True)]
    return {"seconds": seconds, "answers": answers, "awake": awake, "pauses": pauses}


async def overhead(fleet: Fleet, s: aiohttp.ClientSession, name: str) -> dict:
    """The same requests straight to vLLM, and through Traefik and the group, in turns."""
    while (await fleet.main(name).states(s))[name] != "awake":  # until the router knows it, the second copy answers
        await fleet.ask(s, name)
        await asyncio.sleep(1)
    words = fleet.main(name).vllm(name).cmdline()
    direct = f"http://127.0.0.1:{words[words.index('--port') + 1]}"
    times: dict[str, list[dict]] = {"direct": [], "groups": []}
    for _ in range(100):
        times["direct"].append(await ask(s, direct, *body_for(name, MODELS[name], tokens=20)))
        times["groups"].append(await fleet.ask(s, name, tokens=20))
    return {
        way: {k: quantiles([a[k] for a in answers if a["status"] == 200]) for k in ("first", "total")}
        for way, answers in times.items()
    }


@contextlib.contextmanager
def gpu_memory(out: Path):
    """The most memory in use on each GPU, asked for every second."""
    samples = Path("/tmp/gpu-memory.csv")
    query = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits", "-l", "1"]
    with open(samples, "w") as file:
        sampler = subprocess.Popen(query, stdout=file)
    try:
        yield
    finally:
        sampler.terminate()
        sampler.wait()
        peak: dict[str, float] = {}
        for line in samples.read_text().split("\n")[:-1]:  # complete lines only
            index, used = line.split(", ")
            peak[index] = max(peak.get(index, 0), round(float(used) / 1024, 1))
        save(out, "groups", "memory", {"total_gib": round(gpu("memory.total") / 1024, 1), "peak_gib": peak})


@contextlib.asynccontextmanager
async def two_groups(out: Path, names: list[str], members: int):
    """Both groups, with these models loaded. More can join, up to `members`."""
    copied = subprocess.run([sys.executable, "-c", COPY_SPEED], capture_output=True, text=True, check=True).stdout
    empty_ram, fleet = ram_gb(), Fleet(out, names, members)
    start: dict = facts() | {"copy_gb_per_s": round(float(copied), 1)}
    try:
        async with session() as s:
            both = (fleet.one.until_loaded(s, names), fleet.two.until_loaded(s, names))
            start |= {"loaded_s": await asyncio.gather(*both), "ram_gb": round(ram_gb() - empty_ram, 1)}
            save(out, "groups", "start", start)
            for name in names:
                await fleet.until_answered(s, name)
            yield fleet, s
    finally:
        async with session() as s:
            for machine in (fleet.one, fleet.two):
                (out / f"metrics-{machine.log.stem}.txt").write_text(await machine.metrics(s))
        for machine in (fleet.one, fleet.two):
            if machine.process.poll() is None:  # else it is lost already
                machine.lose()


async def groups(out: Path, names: list[str], seconds: int) -> None:
    new, first = names[0], names[1:]
    async with two_groups(out, first, len(names)) as (fleet, s):
        save(out, "groups", "join", await join(fleet, s, names, new))
        save(out, "groups", "overhead", await overhead(fleet, s, new))
        await faults(fleet, s)
        save(out, "groups", "traffic", await traffic(fleet, s, names, schedule(1500, 1, seed=11), seconds))
        save(out, "groups", "traffic-busy", await traffic(fleet, s, names, schedule(900, 3, seed=11), seconds))

        async def lose_and_restart(lost_at: int, started_at: int) -> None:
            await asyncio.sleep(lost_at)
            fleet.one.lose()
            await asyncio.sleep(started_at - lost_at)
            fleet.one.start()

        # Between these times, the plan has requests for both main copies of group one.
        times = {"lost_at": seconds // 8, "started_at": seconds // 2}
        restart = asyncio.create_task(lose_and_restart(**times))
        lost = await traffic(fleet, s, names, schedule(1500, 1, seed=11), seconds)
        await restart
        save(out, "groups", "traffic-lost", lost | times | {"states_at_the_end": await fleet.one.states(s)})


async def crowded(out: Path, names: list[str], seconds: int) -> None:
    """The worst case: one GPU is lost, and on the other one all models have two requests a second."""
    async with two_groups(out, names, len(names)) as (fleet, s):
        fleet.one.lose()
        await asyncio.sleep(5)  # until the router's health checks have noticed it
        plan = sorted((i / 2 + 0.1 * k, name) for k, name in enumerate(names) for i in range(2 * seconds))
        save(out, "groups", "traffic-crowded", await traffic(fleet, s, names, plan, seconds))


if __name__ == "__main__":
    what, folder, models = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    folder.mkdir(parents=True, exist_ok=True)
    if what in ("groups", "crowded"):
        with gpu_memory(folder):
            run = {"groups": groups, "crowded": crowded}[what]
            asyncio.run(run(folder, models or list(MODELS), int(os.environ.get("TRAFFIC_S", "480"))))
    else:
        for one_model in models:
            asyncio.run(solo(folder, one_model))
