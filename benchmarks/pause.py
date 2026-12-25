"""Does vLLM go on correctly after a pause, which is /sleep?level=1&mode=keep and then /wake_up?

    python pause.py OUT

Run it again before you change the vLLM version. It writes OUT/pause.json and the texts of the answers. Its vLLM servers
end with its container.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp
from common import MODELS, Vllm, gpu_gb, save, session, vllm_version

TOPICS = "the sea|a railway station|bread|winter|an old clock|a city map|rain|chess|coffee|bridges".split("|")
CHAT = ("--max-model-len", "8192", "--max-num-seqs")
SERVERS = {  # port, KV cache in GB, share of a GPU with 24 GB, flags
    "chat-4b": (8001, 4, 0.55, (*CHAT, "64")),
    "chat-2b": (8002, 3, 0.4, (*CHAT, "4")),
    "embedding": (8003, 1, 0.15, MODELS["embedding"].flags),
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


class Server(Vllm):
    def __init__(self, s: aiohttp.ClientSession, out: Path, name: str):
        port, kv_gb, share, flags = SERVERS[name]
        memory = ("--gpu-memory-utilization", str(share), "--kv-cache-memory-bytes", str(int(kv_gb * 1e9)))
        super().__init__(s, out, name, MODELS[name].repo, port, *memory, *flags)

    async def sleep(self) -> dict:
        return {"sleep_s": await self.post("/sleep?level=1&mode=keep"), "gpu_gb": round(gpu_gb("used"), 2)}

    async def wake(self) -> dict:
        return {"wake_s": await self.post("/wake_up")}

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


async def chat(server: Server, out: Path, cases: dict) -> None:
    async def paused(tasks: list[asyncio.Task], after: float, hold: float, times: int = 1) -> tuple[list, dict]:
        pauses = []
        for _ in range(times):
            await asyncio.sleep(after)
            down = await server.sleep()
            await asyncio.sleep(hold)
            pauses.append(down | await server.wake())
        return await asyncio.gather(*tasks), {"pauses": pauses}

    def case(what: str, value: dict) -> None:
        cases[f"{server.name}: {what}"] = value
        save(out, "pause", "cases", cases)

    first = await asyncio.gather(*server.stories(8))
    second = await asyncio.gather(*server.stories(8))
    case("8 answers, no pause, run twice", compared(first, second))
    third, how = await paused(server.stories(8), after=0.3 * seconds(first), hold=4)
    case("8 answers, one pause of 4 s", compared(first, third) | how)
    texts = [
        {"first": a["text"], "again": b["text"], "paused": c["text"]}
        for a, b, c in zip(first, second, third, strict=True)
    ]
    (out / f"pause-texts-{server.name}.json").write_text(json.dumps(texts, indent=1))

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


async def embeddings(server: Server) -> dict:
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
    return {"requests": 200, "done_before_pause": done, "largest_difference": largest} | pause


async def turns(one: Server, two: Server) -> dict:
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
    return {"turns": log} | found


async def main(out: Path) -> None:
    save(out, "pause", "vllm", vllm_version())
    chats, cases = [], {}
    async with session() as s:
        for name in ("chat-4b", "chat-2b"):
            server = Server(s, out, name)
            await server.until_healthy()
            await chat(server, out, cases)
            await server.sleep()
            chats.append(server)
        embedder = Server(s, out, "embedding")
        await embedder.until_healthy()
        save(out, "pause", "embedding", await embeddings(embedder))
        await embedder.sleep()
        save(out, "pause", "turns", await turns(*chats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(main(args.out))
