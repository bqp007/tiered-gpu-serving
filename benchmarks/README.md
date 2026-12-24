# Benchmarks

Three questions, each with a program that repeats the measurement.

| Question | Program | Raw results |
| --- | --- | --- |
| How fast does a real model wake, what does it hold while it sleeps, and what do clients wait for in real traffic? | `gpu_bench.py`, on a rented GPU through `modal_app.py` | `results/a100`, `results/h100` |
| What does the member program add to a request, and would Python do as well as Go? | `go-or-python/run.py` | `results/go-or-python.jsonl` |
| Does the whole system survive faults? | [The lab](../lab/README.md) | The test output |

`summary.py` prints every table from the raw results:

```sh
python benchmarks/summary.py benchmarks/results/a100 benchmarks/results/h100
```

## Models on a GPU

The models are open ones of the sizes that product teams serve: an embedding model, a reranker, and chat models from
0.6 to 35 billion parameters. The traffic is chosen, not recorded: each model has active phases of 45 to 180 seconds
with random arrivals and a burst of 10 seconds, and is idle between them. `MODELS` in `gpu_bench.py` has the numbers.

```sh
pip install modal && modal setup
modal run benchmarks/modal_app.py::download                                      # once: about 82 GB of weights
GPU=A100-80GB modal run --detach benchmarks/modal_app.py --job solo --args "solo OUT chat-4b" --minutes 15
GPU=A100-80GB RAM_GB=160 modal run --detach benchmarks/modal_app.py --job group --args "group OUT" --minutes 80
modal volume get tgs-bench solo benchmarks/results/
```

`solo` starts each model alone, sends it to sleep and wakes it six times, and compares one answer before and after. It
also compares answers without a sleep, because some models give slightly different numbers each time
(`repeat-*.json` in `results/a100`).
`group` puts all of them in one sleep group with the files of this repository, then measures the added delay, single
requests, two busy neighbours, 25 minutes of light and 15 minutes of heavy traffic, and three faults: a killed server,
a killed engine and a frozen engine. `failures OUT` starts the group and runs only the faults.

A rented container has no Docker and no MIG, so these runs start `sleep-group/start.py` without its container and do not
cover warm slices.
