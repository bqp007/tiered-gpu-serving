"""Print the tables of the GPU benchmark from its raw results.

python benchmarks/summary.py benchmarks/results/a100 benchmarks/results/h100
"""

import json
import math
import sys
from pathlib import Path
from statistics import mean, median

ORDER = ("embedding", "reranker", "chat-600m", "chat-2b", "chat-4b", "chat-26b", "chat-35b")


def read(folder: Path, name: str) -> dict | list | None:
    file = folder / f"{name}.json"
    return json.loads(file.read_text()) if file.exists() else None


def quantile(values: list[float], q: float) -> float:
    """The smallest value that at least a share `q` of the values does not exceed."""
    return sorted(values)[math.ceil(q * len(values)) - 1]


def table(title: str, head: list[str], rows: list[list]) -> None:
    print(f"\n### {title}\n\n| {' | '.join(head)} |\n|{' --- |' * len(head)}")
    for row in rows:
        print(f"| {' | '.join(f'{v:.2f}' if isinstance(v, float) else str(v) for v in row)} |")


def alone(folder: Path) -> None:
    rows, speed = [], []
    for name in ORDER:
        r = read(folder, f"solo-{name}")
        if r is None or "error" in r:
            continue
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


def traffic(folder: Path, name: str) -> None:
    r = read(folder, name)
    if r is None:
        return
    rows = []
    for model in (*ORDER, "all"):
        answers = [a for a in r["answers"] if model in (a["name"], "all")]
        good = [a for a in answers if a["status"] == 200]
        woken, awake = ([a["first"] for a in good if a["asleep_before"] is state] for state in (True, False))
        if good:
            every = [a["first"] for a in good]
            rows.append([model, len(answers), len(answers) - len(good), len(woken)])
            rows[-1] += [quantile(awake, 0.5) if awake else "–", quantile(woken, 0.5) if woken else "–"]
            rows[-1] += [quantile(every, q) for q in (0.5, 0.95, 0.99)] + [max(every)]
    head = ["Model", "Requests", "Errors", "Found it asleep", "First token p50 awake, s", "p50 asleep, s"]
    title = f"{folder.name}: {r['seconds'] // 60} minutes of traffic, activity ×{r['activity']}"
    table(title, [*head, "p50 all, s", "p95, s", "p99, s", "Longest, s"], rows)
    use, memory = mean(r["gpu_percent"]), r["gpu_gb"]
    print(
        f"\nGPU in use {use:.0f}% of the time; GPU memory {mean(memory):.1f} GB on average, {max(memory):.1f} at most."
    )


def group(folder: Path) -> None:
    if start := read(folder, "group-start"):
        print(f"\n## {folder.name}: one sleep group\n\n{json.dumps(start)}")
    if over := read(folder, "group-overhead"):
        rows = [[way, *(over[way][k][q] * 1000 for k in ("first", "total") for q in ("p50", "p99"))] for way in over]
        head = ["Way", "First token p50, ms", "p99, ms", "Full answer p50, ms", "p99, ms"]
        table("The same requests, straight to vLLM and through the group", head, rows)
    if turns := read(folder, "group-turns"):
        rows = []
        for model in ORDER:
            for asleep in (False, True):
                first = [a["first"] for a in turns if a["name"] == model and a["asleep_before"] is asleep]
                if first:
                    rows.append([model, "asleep" if asleep else "awake", len(first), median(first), max(first)])
        table("One request at a time", ["Model", "Before", "Requests", "First token p50, s", "Longest, s"], rows)
        print(f"\nErrors: {sum(a['status'] != 200 for a in turns)} of {len(turns)}")
    if beside := read(folder, "group-neighbours"):
        rows = [
            [k, v["workers"], v["rps"], v["first"]["p50"], v["first"]["p95"], v["errors"]] for k, v in beside.items()
        ]
        table(
            "Two awake models on one GPU",
            ["chat-4b", "Clients", "Requests/s", "First token p50, s", "p95, s", "Errors"],
            rows,
        )
    traffic(folder, "group-traffic")
    traffic(folder, "group-traffic-busy")
    if failures := read(folder, "group-failures"):
        print("\n### Failures\n")
        for case, seen in failures.items():
            print(f"- {case}: {json.dumps(seen)}")


for argument in sys.argv[1:]:
    alone(Path(argument))
    group(Path(argument))
