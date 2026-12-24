"""Print the tables of the GPU benchmark from its raw results.

python benchmarks/summary.py benchmarks/results/a100 benchmarks/results/h100
"""

import json
import math
import sys
from pathlib import Path
from statistics import median

SEEN = ["Requests", "Answered", "Cut", "Refused or failed", "Longest wait, s"]  # what `_seen` returns
ORDER = ("embedding", "reranker", "chat-600m", "chat-2b", "chat-4b", "chat-26b", "chat-35b")


def read(folder: Path, name: str) -> dict:
    file = folder / f"{name}.json"
    return json.loads(file.read_text()) if file.exists() else {}


def quantile(values: list[float], q: float) -> float:
    """The smallest value that at least a share `q` of the values does not exceed."""
    return sorted(values)[math.ceil(q * len(values)) - 1]


def table(title: str, head: list[str], rows: list[list]) -> None:
    print(f"\n### {title}\n\n| {' | '.join(head)} |\n|{' --- |' * len(head)}")
    for row in rows:
        print(f"| {' | '.join(f'{v:.2f}' if isinstance(v, float) else str(v) for v in row)} |")


def alone(folder: Path) -> None:
    rows, speed, found = [], [], read(folder, "solo")
    for name in (n for n in ORDER if n in found and "error" not in found[n]):
        r = found[name]
        of = {key: median(c[key] for c in r["cycles"]) for key in r["cycles"][0]}
        rows.append(
            [name, r["weights_gb"], r["cap_gb"], r["awake"]["gpu_gb"], of["asleep_gpu_gb"]]
            + [of["asleep_ram_gb"] - r["awake"]["ram_gb"]]
            + [f"{r['start_s']:.0f}", of["sleep_s"], of["wake_s"], max(c["wake_s"] for c in r["cycles"])]
            + [of["first_after_wake_s"], r["awake"]["first"]["p50"], all(c["same_answer"] for c in r["cycles"])]
        )
        for s in r["speed"]:
            speed.append(
                [name, s["workers"], s["rps"], f"{s['tokens_per_s']:.0f}", s["first"]["p50"], s["first"]["p95"]]
            )
            speed[-1].append(s["errors"])
    if rows:
        head = [
            "Model",
            "Weights, GB",
            "Limit, GB",
            "GPU awake, GB",
            "GPU asleep, GB",
            "RAM added by sleep, GB",
            "Cold start, s",
        ]
        head += ["Sleep, s", "Wake, s", "Slowest wake, s", "First token after a wake, s", "First token awake, s"]
        table(f"{folder.name}: each model alone", [*head, "Same answer"], rows)
        head = ["Model", "Clients", "Requests/s", "Tokens/s", "First token p50, s", "p95, s", "Errors"]
        table(f"{folder.name}: speed of each model alone", head, speed)


def groups(folder: Path) -> None:
    """Two sleep groups that hold each other's second copies."""
    found = read(folder, "groups")
    if start := found.get("start"):
        print(f"\n## {folder.name}: two sleep groups\n\n{json.dumps(start)}")
        print(f"\nGPU memory: {json.dumps(found['memory'])}")
    if over := found.get("overhead"):
        rows = [[way, *(over[way][k][q] * 1000 for k in ("first", "total") for q in ("p50", "p99"))] for way in over]
        head = ["Way", "First token p50, ms", "p99, ms", "Full answer p50, ms", "p99, ms"]
        table("The same requests, straight to vLLM and through Traefik and tgs-gpu", head, rows)
    if faults := found.get("faults"):
        rows = []
        for case, f in faults.items():
            hit = [a for a in f["answers"] if a["name"] == f["name"] and a["at"] >= f["at"] - 1]
            rows.append([case, f["name"], f["found_s"], *_seen(hit), f["answered_by_second_copy"]])
            rows[-1].append(f"{f['back_s']:.0f}")
        head = ["Fault", "Model", "Found after, s", *SEEN]
        head += ["Answered by the second copy", "Main copy answers again after, s"]
        table("Faults of a main copy, at two requests per second", head, rows)
    if join := found.get("join"):
        rows = [[f"{join['new']} joins", *_seen(join["answers"])]]
        table("The others, while a deployment joins", ["", *SEEN], rows)
        print(f"\nLoaded after {join['loaded_s']} s; its first answer: {join['first']}")
    rows = []
    for name in ("traffic", "traffic-busy", "traffic-lost", "traffic-crowded"):
        if run := found.get(name):
            waits = [a["first"] for a in run["answers"] if a["status"] == 200]
            gaps = [a["gap"] for a in run["answers"] if a["status"] == 200]
            rows.append([name, *_seen(run["answers"]), *(quantile(waits, q) for q in (0.5, 0.95, 0.99))])
            pauses = sum(sum(group.values()) for group in run["pauses"])
            rows[-1] += [sum(w > 1 for w in waits), pauses, sum(g > 1 for g in gaps), max(gaps)]
    head = ["Traffic", *SEEN, "p50, s", "p95, s", "p99, s"]
    head += ["Waited over 1 s", "Pauses", "Answers that stopped over 1 s", "Longest stop, s"]
    if rows:
        table("Traffic of all models", head, rows)


def _seen(answers: list[dict]) -> list:
    """All, answered, cut after the first part, refused or failed before it, and the longest wait for a first part."""
    good = [a for a in answers if a["status"] == 200]
    cut = sum(a["status"] == 0 and a["first"] is not None for a in answers)
    return [len(answers), len(good), cut, len(answers) - len(good) - cut, max((a["first"] for a in good), default=0.0)]


def pauses(folder: Path) -> None:
    """Does vLLM go on correctly after a pause?"""
    if found := read(folder, "pause"):
        cases = found["cases"] | {
            f"{name}: two models take turns": found["turns"][name] for name in ("chat-4b", "chat-2b")
        }
        head = ["Case", "Answers", "Same text", "Tokens", "Longest stop, s", "Errors"]
        keys = ("answers", "identical", "tokens", "longest_gap_s", "errors")
        rows = [[case, *(seen.get(key, "") for key in keys)] for case, seen in cases.items()]
        table(f"{folder.name}: answers with a pause", head, rows)
        print(f"\nembedding: {json.dumps(found['embedding'])}")


for argument in sys.argv[1:]:
    alone(Path(argument))
    groups(Path(argument))
    pauses(Path(argument))
