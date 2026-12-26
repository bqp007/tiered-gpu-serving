"""What do clients see when models share a GPU? Two sleep groups hold each other's second copies, behind one Traefik.

    python sleep_groups.py OUT SECONDS NEW MODEL MODEL... [--no-faults]

In this order: the model NEW joins the others, faults of the first and of the last of these others, then four traffic
runs of SECONDS each. With one GPU, each group gets half of it. Writes OUT/sleep_groups.json. The models are in
common.py. Needs Traefik and tini, and `controller/` in PYTHONPATH.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import aiohttp
import psutil
from common import MODELS, ask, facts, gpu_gb, percentiles, ram_gb, request_for, save, session

from tgs import settings as tgs
from tgs.commands.files import write_files
from tgs.settings import load_keys

FILE = "sleep_groups"  # of the results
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
        files = ["-settings", str(self.settings), "-keys", str(self.settings.parents[2] / "keys/keys.json")]
        command = ["tini", "-s", "--", "tgs-gpu", *files, "-listen", self.address]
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
    """The files of `tgs files` for two sleep groups, and one Traefik with the settings of router/."""

    def __init__(self, out: Path, names: list[str], members: int):
        """`names` are loaded from the start. More can join, up to `members`."""
        self.files = Path("/tmp/files")
        gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
        memory_gb = 80
        for_other_group = 0 if gpus > 1 else memory_gb / 2  # two groups on one GPU: half of it each
        self.company = tgs.Company(
            prometheus=tgs.Prometheus("", tgs.Queries("", "", "", "", "", "")),
            gpu_types={"gpu": tgs.GpuType(memory_gb)},
            machines={"here": tgs.Machine("127.0.0.1", "gpu", 2)},
            router=tgs.Router("models.internal", (tgs.RouterInstance("router", ""),)),
            sleep_groups={"one": tgs.SleepGroup("here", 0, 512), "two": tgs.SleepGroup("here", 1, 512)},
            placement=tgs.Placement(sleeping_memory_gb=2 + for_other_group / members),
        )
        self.records = {}
        for name, model in MODELS.items():
            path, body = request_for(name, tokens=1)
            body = {k: v for k, v in body.items() if k not in ("model", "stream")}
            self.records[name] = tgs.Deployment(
                name=name, team="benchmark", model=model.repo, engine="vllm", gpu_type="gpu",
                tier="sleep_group", may_share=True, weights_gb=model.weights_gb, awake_memory_gb=model.cap_gb,
                serving_flags=model.flags, warm_up=tgs.WarmUp(path, body),
            )  # fmt: skip
        self.write(names)
        routes = Path("/etc/traefik/routes")
        routes.parent.mkdir(exist_ok=True)
        routes.symlink_to(self.files / "router/routes")
        with open(out / "traefik.log", "w") as log:
            settings = "--configFile=/repo/router/traefik.yaml"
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
        write_files(self.company, records, self.files)
        self.keys = load_keys(self.files / "keys.json")

    def main(self, name: str) -> Machine:
        return self.one if name in MAIN_IN_ONE else self.two

    async def ask(self, s: aiohttp.ClientSession, name: str, tokens: int = 100) -> dict:
        at = time.time()
        headers = {"Host": f"{name}.{self.company.router.domain}", "Authorization": f"Bearer {self.keys[name][0]}"}
        answer = await ask(s, "http://127.0.0.1:80", *request_for(name, tokens), headers)
        return {"at": round(at, 2), "name": name} | answer

    async def until_answered(self, s: aiohttp.ClientSession, name: str) -> dict:
        """Traefik has to see the new route, and that the copy is ready."""
        for _ in range(60):
            if (answer := await self.ask(s, name, tokens=20))["status"] == 200:
                return answer
            await asyncio.sleep(1)
        raise RuntimeError(f"no answer through the router: {answer}")


@contextlib.asynccontextmanager
async def two_groups(out: Path, names: list[str], members: int):
    """Both groups, once all of these models have loaded."""
    copied = subprocess.run([sys.executable, "-c", COPY_SPEED], capture_output=True, text=True, check=True).stdout
    empty_ram, fleet = ram_gb(), Fleet(out, names, members)
    try:
        async with session() as s:
            loaded = await asyncio.gather(fleet.one.until_loaded(s, names), fleet.two.until_loaded(s, names))
            held = {"groups_ram_gb": round(ram_gb() - empty_ram, 1)}
            save(out, FILE, "start", facts() | {"copy_gb_per_s": round(float(copied), 1), "loaded_s": loaded} | held)
            for name in names:
                await fleet.until_answered(s, name)
            yield fleet, s
    finally:
        for machine in (fleet.one, fleet.two):
            if machine.process.poll() is None:  # else it is lost already
                machine.lose()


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
        save(out, FILE, "memory", {"total_gib": round(gpu_gb("total"), 1), "peak_gib": peak})


# --- A model joins, and what the router and tgs-gpu add ----------------------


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


async def join(fleet: Fleet, s: aiohttp.ClientSession, new: str, old: list[str]) -> dict:
    """A deployment joins both groups, one after the other, while the others have traffic."""
    began = time.time()
    async with steady(fleet, s, dict.fromkeys(old, 0.5)) as answers:
        fleet.write([new, *old], old)
        in_one = await fleet.one.until_loaded(s, [new])
        fleet.write([new, *old])
        in_two = await fleet.two.until_loaded(s, [new])
        first = await fleet.until_answered(s, new)
    return {"new": new, "at": began, "loaded_s": [in_one, in_two], "first": first, "answers": answers}


async def overhead(fleet: Fleet, s: aiohttp.ClientSession, name: str) -> dict:
    """The same requests straight to vLLM, and through Traefik and the group, in turns."""
    while (await fleet.main(name).states(s))[name] != "awake":  # until the router knows it, the second copy answers
        await fleet.ask(s, name)
        await asyncio.sleep(1)
    words = fleet.main(name).vllm(name).cmdline()
    direct = f"http://127.0.0.1:{words[words.index('--port') + 1]}"
    times: dict[str, list[dict]] = {"direct": [], "groups": []}
    for _ in range(100):
        times["direct"].append(await ask(s, direct, *request_for(name, tokens=20)))
        times["groups"].append(await fleet.ask(s, name, tokens=20))
    return {
        way: {k: percentiles([a[k] for a in answers if a["status"] == 200]) for k in ("first", "total")}
        for way, answers in times.items()
    }


# --- Faults ------------------------------------------------------------------


def freeze(engine: psutil.Process, seconds: float) -> None:
    engine.suspend()
    asyncio.get_running_loop().call_later(seconds, engine.resume)


async def faults(out: Path, fleet: Fleet, s: aiohttp.ClientSession, first: str, last: str) -> None:
    """Each fault hits the main copy of one model with two requests per second. The other one has traffic too."""
    cases = {
        "server killed": (first, last, lambda machine, name: machine.vllm(name).kill()),
        "engine killed": (last, first, lambda machine, name: machine.engine(name).kill()),
        "engine frozen": (first, last, lambda machine, name: machine.engine(name).suspend()),
        "engine frozen for 7 s": (first, last, lambda machine, name: freeze(machine.engine(name), 7)),
    }
    result = {}
    for case, (name, beside, act) in cases.items():
        machine = fleet.main(name)
        second = fleet.two if machine is fleet.one else fleet.one
        async with steady(fleet, s, {name: 2, beside: 1}) as answers:
            await asyncio.sleep(10)
            before = await second.count(s, "wait_seconds_count")
            act(machine, name)
            at = time.time()
            found_s = await machine.until_ready(s, name, False, limit_s=60)
            back_s = await machine.until_ready(s, name, True, limit_s=1800)
            await asyncio.sleep(10)
        by_second = (await second.count(s, "wait_seconds_count") - before)[name]
        result[case] = {
            "name": name, "at": round(at, 2), "found_s": found_s, "back_s": back_s,
            "answered_by_second_copy": by_second, "answers": answers,
        }  # fmt: skip
        save(out, FILE, "faults", result)


# --- Traffic -----------------------------------------------------------------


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


async def send(fleet: Fleet, s: aiohttp.ClientSession, names: list[str], plan: list, seconds: int) -> dict:
    """The first `seconds` of the plan, from its first request on."""
    begin, answers = plan[0][0], []
    machines = (fleet.one, fleet.two)
    pauses = [await machine.count(s, "pauses_total") for machine in machines]
    began = time.perf_counter()

    async def one(at: float, name: str) -> None:
        await asyncio.sleep(max(0, began + at - time.perf_counter()))
        answers.append(await fleet.ask(s, name) | {"at": round(at, 2)})

    requests = [one(at - begin, name) for at, name in plan if at < begin + seconds and name in names]
    await asyncio.gather(asyncio.sleep(seconds), *requests)
    pauses = [await machine.count(s, "pauses_total") - before for machine, before in zip(machines, pauses, strict=True)]
    return {"seconds": seconds, "answers": answers, "pauses": pauses}


async def traffic(out: Path, fleet: Fleet, s: aiohttp.ClientSession, names: list[str], seconds: int) -> None:
    runs = {}
    light, heavy = schedule(1500, 1, seed=11), schedule(900, 3, seed=11)
    runs["light traffic"] = await send(fleet, s, names, light, seconds)
    save(out, FILE, "traffic", runs)
    runs["heavy traffic"] = await send(fleet, s, names, heavy, seconds)
    save(out, FILE, "traffic", runs)

    lost_at, started_at = seconds // 8, seconds // 2

    async def lose_and_restart() -> None:
        await asyncio.sleep(lost_at)
        fleet.one.lose()
        await asyncio.sleep(started_at - lost_at)
        fleet.one.start()

    restart = asyncio.create_task(lose_and_restart())
    runs["light, one group lost"] = await send(fleet, s, names, light, seconds)
    await restart
    at_the_end = await fleet.one.states(s)
    runs["light, one group lost"] |= {"lost_at": lost_at, "started_at": started_at, "states_at_the_end": at_the_end}
    save(out, FILE, "traffic", runs)

    fleet.one.lose()
    await asyncio.sleep(5)  # until the router's health checks have noticed it
    # Each model has two requests a second, more than fit on one GPU at once.
    all_busy = sorted((i / 2 + 0.1 * k, name) for k, name in enumerate(names) for i in range(2 * seconds))
    runs["all busy, one group lost"] = await send(fleet, s, names, all_busy, seconds)
    save(out, FILE, "traffic", runs)


async def main(out: Path, seconds: int, new: str, old: list[str], with_faults: bool) -> None:
    names = [new, *old]
    with gpu_memory(out):
        async with two_groups(out, old, members=len(names)) as (fleet, s):
            save(out, FILE, "join", await join(fleet, s, new, old))
            save(out, FILE, "overhead", await overhead(fleet, s, new))
            if with_faults:
                await faults(out, fleet, s, old[0], old[-1])
            await traffic(out, fleet, s, names, seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("seconds", type=int)
    parser.add_argument("new", choices=MODELS)
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--no-faults", action="store_true", help="large models load for minutes after each fault")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(main(args.out, args.seconds, args.new, args.models, not args.no_faults))
