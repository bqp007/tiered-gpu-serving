"""Print the tables of the raw results.

    python benchmarks/summary.py benchmarks/results/a100 benchmarks/results/h100

Needs only Python.
"""

import json
import math
import sys
from pathlib import Path
from statistics import median

SEEN = ["Requests", "Answered", "Cut", "Refused or failed", "Longest wait, s"]  # what `_seen` returns


def read(folder: Path, name: str) -> dict:
    file = folder / f"{name}.json"
    return json.loads(file.read_text()) if file.exists() else {}


def percentile(values: list[float], share: float) -> float:
    """The smallest value that at least this share of the values does not exceed."""
    return sorted(values)[math.ceil(share * len(values)) - 1]


def table(title: str, head: list[str], rows: list[list]) -> None:
    print(f"\n### {title}\n\n| {' | '.join(head)} |\n|{' --- |' * len(head)}")
    for row in rows:
        print(f"| {' | '.join(f'{v:.2f}' if isinstance(v, float) else str(v) for v in row)} |")


def one_model(folder: Path) -> None:
    rows, speed = [], []
    for name, r in read(folder, "one_model").items():
        if "error" in r:
            print(f"\n{folder.name}, {name}: {r['error']}")
            continue
        of = {key: median(c[key] for c in r["cycles"]) for key in r["cycles"][0]}
        first = median(c["wake_s"] + c["first_after_wake_s"] for c in r["cycles"])
        rows.append([name, r["weights_gb"], r["cap_gb"], r["awake"]["gpu_gb"], of["asleep_gpu_gb"]])
        rows[-1] += [of["asleep_ram_gb"] - r["awake"]["ram_gb"], f"{r['start_s']:.0f}", of["sleep_s"], of["wake_s"]]
        rows[-1] += [max(c["wake_s"] for c in r["cycles"]), first, r["awake"]["first"]["p50"]]
        rows[-1].append(all(c["same_answer"] for c in r["cycles"]))
        for s in r["speed"]:
            speed.append([name, s["workers"], s["rps"], s["tokens_per_s"]])
            speed[-1] += [s["first"]["p50"], s["first"]["p95"], s["errors"]]
    if rows:
        head = ["Model", "Weights, GB", "Limit, GB", "GPU memory awake, GB", "GPU memory asleep, GB"]
        head += ["RAM added by sleep, GB", "Cold start, s", "Sleep, s", "Weights back on the GPU, s", "Slowest, s"]
        head += ["Wake and first token, s", "First token when awake, s", "Same answer"]
        table(f"{folder.name}: each model alone", head, rows)
        head = ["Model", "Clients", "Requests/s", "Tokens/s", "First token p50, s", "p95, s", "Errors"]
        table(f"{folder.name}: speed of each model alone", head, speed)


def sleep_groups(folder: Path) -> None:
    """Two sleep groups that hold each other's second copies."""
    found = read(folder, "sleep_groups")
    if start := found.get("start"):
        print(f"\n## {folder.name}: two sleep groups\n\n{json.dumps(start)}")
        print(f"\nGPU memory: {json.dumps(found['memory'])}")
    if over := found.get("overhead"):
        columns = [(part, value) for part in ("first", "total") for value in ("p50", "slowest")]
        rows = [[way, *(times[part][value] * 1000 for part, value in columns)] for way, times in over.items()]
        head = ["Way", "First token p50, ms", "Slowest, ms", "Full answer p50, ms", "Slowest, ms"]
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
    if traffic := found.get("traffic"):
        rows = []
        for name, run in traffic.items():
            waits = [a["first"] for a in run["answers"] if a["status"] == 200]
            gaps = [a["gap"] for a in run["answers"] if a["status"] == 200]
            rows.append([name, *_seen(run["answers"]), *(percentile(waits, share) for share in (0.5, 0.95, 0.99))])
            pauses = sum(sum(group.values()) for group in run["pauses"])
            rows[-1] += [sum(w > 1 for w in waits), pauses, sum(g > 1 for g in gaps), max(gaps)]
        head = ["Traffic", *SEEN, "p50, s", "p95, s", "p99, s"]
        head += ["Waited over 1 s", "Pauses", "Answers that stopped over 1 s", "Longest stop, s"]
        table("Traffic of all models", head, rows)


def _seen(answers: list[dict]) -> list:
    """All, answered, cut after the first part, refused or failed before it, and the longest wait for a first part."""
    good = [a for a in answers if a["status"] == 200]
    cut = sum(a["status"] == 0 and a["first"] is not None for a in answers)
    return [len(answers), len(good), cut, len(answers) - len(good) - cut, max((a["first"] for a in good), default=0.0)]


def pause(folder: Path) -> None:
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


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        one_model(Path(argument))
        sleep_groups(Path(argument))
        pause(Path(argument))
