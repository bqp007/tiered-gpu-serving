"""Does vLLM go on correctly after a pause, which is /sleep?level=1&mode=keep and then /wake_up?

    python pause.py OUT

Run it again before you change the vLLM version. It writes OUT/pause.json and the texts of the answers.
"""

import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

OUT = Path(sys.argv[1])
TOPICS = "the sea|a railway station|bread|winter|an old clock|a city map|rain|chess|coffee|bridges".split("|")
CHAT = ("--max-model-len", "8192", "--max-num-seqs")
MODELS = {  # name: repository, port, KV cache in GB, share of the GPU, flags
    "chat-4b": ("Qwen/Qwen3-4B-Instruct-2507", 8001, 4, 0.55, (*CHAT, "64")),
    "chat-2b": ("Qwen/Qwen3.5-2B", 8002, 3, 0.4, (*CHAT, "4")),
    "embedding": ("Qwen/Qwen3-Embedding-0.6B", 8003, 1, 0.15, ("--runner", "pooling", "--max-model-len", "4096")),
}
CITY = {
    "type": "object",
    "properties": {"name": {"type": "string", "maxLength": 20}, "people": {"type": "integer"}},
    "required": ["name", "people"],
    "additionalProperties": False,
}
CITIES = {
    "type": "object",
    "properties": {"cities": {"type": "array", "minItems": 12, "maxItems": 12, "items": CITY}},
    "required": ["cities"],
    "additionalProperties": False,
}
FORMAT = {"type": "json_schema", "json_schema": {"name": "cities", "schema": CITIES}}
result: dict = {"cases": {}}


def save(where: dict, name: str, value: object) -> None:
    where[name] = value
    (OUT / "pause.json").write_text(json.dumps(result, indent=1))
    print(time.strftime("[%H:%M:%S]"), name, json.dumps(value)[:700], flush=True)


def gpu_gb() -> float:
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return round(float(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()[0]) / 1024, 2)


class Server:
    def __init__(self, session: aiohttp.ClientSession, name: str):
        self.name, self.session = name, session
        self.repo, port, self.kv_gb, self.share, self.flags = MODELS[name]
        self.url, self.port = f"http://127.0.0.1:{port}", str(port)

    async def start(self) -> None:
        command = [
            "vllm", "serve", self.repo, "--served-model-name", self.name, "--host", "127.0.0.1", "--port", self.port,
            "--enable-sleep-mode", "--gpu-memory-utilization", str(self.share),
            "--kv-cache-memory-bytes", str(int(self.kv_gb * 1e9)), *self.flags,
        ]  # fmt: skip
        with open(OUT / f"{self.name}.log", "w") as log:
            env = os.environ | {"VLLM_SERVER_DEV_MODE": "1"}
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        while not await self.healthy():
            if process.poll() is not None:
                raise RuntimeError((OUT / f"{self.name}.log").read_text()[-3000:])
            await asyncio.sleep(0.5)

    async def healthy(self) -> bool:
        try:
            async with self.session.get(f"{self.url}/health") as answer:
                return answer.status == 200
        except aiohttp.ClientError:
            return False

    async def _change(self, path: str) -> float:
        """Its seconds."""
        began = time.perf_counter()
        async with self.session.post(self.url + path) as answer:
            answer.raise_for_status()
        return round(time.perf_counter() - began, 3)

    async def sleep(self, mode: str = "keep") -> dict:
        return {"sleep_s": await self._change(f"/sleep?level=1&mode={mode}"), "gpu_gb": gpu_gb()}

    async def wake(self) -> dict:
        return {"wake_s": await self._change("/wake_up")}

    async def write(self, prompt: str, tokens: int = 300, **options: object) -> dict:
        """One streamed answer, with the time of each part."""
        body = {"model": self.name, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "stream": True}
        body |= {"stream_options": {"include_usage": True}} | options
        text, count, at, error = "", None, [], None
        try:
            async with self.session.post(f"{self.url}/v1/completions", json=body) as answer:
                async for line in answer.content:
                    if not line.startswith(b"data: {"):
                        continue
                    part = json.loads(line[6:])
                    count = (part.get("usage") or {}).get("completion_tokens", count)
                    for choice in part.get("choices", ()):
                        text += choice["text"]
                        at.append(time.perf_counter())
        except aiohttp.ClientError as problem:
            error = repr(problem)[:200]
        return {"text": text, "tokens": count, "at": at, "error": error}

    def stories(self, count: int, tokens: int = 300) -> list[asyncio.Task]:
        prompts = [f"Write a long, detailed story about {TOPICS[i % 10]} (number {i}).\n\n" for i in range(count)]
        return [asyncio.create_task(self.write(prompt, tokens, ignore_eos=True)) for prompt in prompts]


def seen(answers: list[dict]) -> dict:
    gaps = [b - a for answer in answers for a, b in zip(answer["at"], answer["at"][1:], strict=False)]
    return {
        "answers": len(answers),
        "tokens": sorted({answer["tokens"] or 0 for answer in answers}),
        "longest_gap_s": round(max(gaps, default=0), 2),
        "errors": [answer["error"] for answer in answers if answer["error"]],
    }


def compared(before: list[dict], after: list[dict]) -> dict:
    return {"identical": sum(a["text"] == b["text"] for a, b in zip(before, after, strict=True))} | seen(after)


def seconds(answers: list[dict]) -> float:
    return max(answer["at"][-1] - answer["at"][0] for answer in answers)


async def chat(server: Server) -> None:
    async def paused(tasks: list[asyncio.Task], after: float, hold: float, times: int = 1) -> tuple[list, dict]:
        pauses = []
        for _ in range(times):
            await asyncio.sleep(after)
            down = await server.sleep()
            await asyncio.sleep(hold)
            pauses.append(down | await server.wake())
        return await asyncio.gather(*tasks), {"pauses": pauses}

    def case(what: str, value: dict) -> None:
        save(result["cases"], f"{server.name}: {what}", value)

    first = await asyncio.gather(*server.stories(8))
    second = await asyncio.gather(*server.stories(8))
    case("8 answers, no pause, run twice", compared(first, second))
    third, how = await paused(server.stories(8), after=0.3 * seconds(first), hold=4)
    case("8 answers, one pause of 4 s", compared(first, third) | how)
    texts = [
        {"first": a["text"], "again": b["text"], "paused": c["text"]}
        for a, b, c in zip(first, second, third, strict=True)
    ]
    (OUT / f"pause-texts-{server.name}.json").write_text(json.dumps(texts, indent=1))

    alone, again = await asyncio.gather(*server.stories(1)), await asyncio.gather(*server.stories(1))
    case("1 answer, no pause, run twice", compared(alone, again))
    again, how = await paused(server.stories(1), after=seconds(alone) / 5, hold=1, times=3)
    case("1 answer, three pauses of 1 s", compared(alone, again) | how)

    def cities() -> list[asyncio.Task]:
        prompt = "List twelve cities as JSON.\n"
        return [asyncio.create_task(server.write(prompt, 600, response_format=FORMAT)) for _ in range(3)]

    first = await asyncio.gather(*cities())
    second, how = await paused(cities(), after=seconds(first) / 2, hold=1)
    valid = [len(json.loads(answer["text"])["cities"]) == 12 for answer in second]
    case("3 answers in a JSON schema, one pause of 1 s", compared(first, second) | {"valid": valid} | how)

    writing = server.stories(6)
    await asyncio.sleep(1)
    pause = await server.sleep()
    writing[0].cancel()
    late = asyncio.create_task(server.write("Write a story.\n\n", 50))
    await asyncio.sleep(2)
    how = {"late_answered_before_wake": late.done()} | pause | await server.wake()
    case("a client leaves and one arrives in the pause", seen([*await asyncio.gather(*writing[1:]), await late]) | how)


async def embeddings(server: Server) -> None:
    async def embed(i: int) -> list[float]:
        body = {"model": server.name, "input": f"{TOPICS[i % 10]} {i} " * 300}
        async with server.session.post(f"{server.url}/v1/embeddings", json=body) as answer:
            answer.raise_for_status()
            return (await answer.json())["data"][0]["embedding"]

    before = await asyncio.gather(*map(embed, range(200)))
    tasks = [asyncio.create_task(embed(i)) for i in range(200)]
    await asyncio.sleep(0.25)
    pause = await server.sleep()
    done = sum(task.done() for task in tasks)
    await asyncio.sleep(2)
    pause |= await server.wake()
    after = await asyncio.gather(*tasks)
    largest = max(abs(x - y) for a, b in zip(before, after, strict=True) for x, y in zip(a, b, strict=True))
    save(result, "embedding", {"requests": 200, "done_before_pause": done, "largest_difference": largest} | pause)


async def turns(one: Server, two: Server) -> None:
    """Two busy models take turns on the GPU, three each."""
    await one.wake()
    writing = {one.name: one.stories(4, 600)}
    log = []
    awake, other = one, two
    for _ in range(6):
        await asyncio.sleep(1.2)
        change = await awake.sleep()
        log.append({"to": other.name} | change | await other.wake())
        if other.name not in writing:
            writing[other.name] = other.stories(4, 600)
        awake, other = other, awake
    found = {}
    for server, next_one in ((awake, other), (other, None)):
        answers = await asyncio.gather(*writing[server.name])
        found[server.name] = seen(answers)
        await server.sleep()
        if next_one:
            await next_one.wake()
    save(result, "turns", {"turns": log} | found)


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(1)
    version = subprocess.run(["vllm", "--version"], capture_output=True, text=True).stdout.strip().split("\n")[-1]
    save(result, "vllm", version)
    timeout, connector = aiohttp.ClientTimeout(total=300), aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        one, two, embedder = (Server(session, name) for name in MODELS)
        for server in (one, two):
            await server.start()
            await chat(server)
            await server.sleep()
        await embedder.start()
        await embeddings(embedder)
        await embedder.sleep()
        await turns(one, two)


if __name__ == "__main__":
    asyncio.run(main())
