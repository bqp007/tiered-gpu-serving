# Benchmarks

| Question | Program | Raw results |
| --- | --- | --- |
| How fast does a real model wake, and what does it hold while it sleeps? | `gpu_bench.py solo` | `solo.json` in `results/a100` and `results/h100` |
| What do clients see when a server or a GPU fails, a deployment joins, or traffic is heavy? | `gpu_bench.py groups` | `groups.json` in `results/a100` |
| And when every model is busy while a GPU is lost? | `gpu_bench.py crowded` | The same file, `traffic-crowded` |
| Does an answer go on correctly after a pause? | `pause.py` | `results/a10g/pause.json` |
| Does the whole system survive faults, with SSH, Docker and two routers? | [The lab](../lab/README.md) | The test output |

`summary.py` prints every table from the raw results:

```sh
python benchmarks/summary.py benchmarks/results/a100 benchmarks/results/h100 benchmarks/results/a10g
```

## Models and traffic

The models are open ones of the sizes that product teams serve: an embedding model, a reranker, and chat models from
0.6 to 35 billion parameters. The traffic is chosen, not recorded: each model has active phases of 45 to 180 seconds
with random arrivals and a burst of up to 10 seconds, and is idle between them. `MODELS` in `gpu_bench.py` has the numbers.

## Run them

On a machine with a GPU, in the image of [tgs-gpu](../machines/gpu/README.md):

```sh
docker run --rm --gpus device=0 --shm-size 8g -v "$PWD/benchmarks:/b" -v /srv/hf-cache:/root/.cache/huggingface \
    --entrypoint python3 tgs-gpu:v1 /b/pause.py /b/results/my-gpu
```

Run `pause.py` again before you change the vLLM version. `gpu_bench.py` also needs Traefik and tini, so
`modal_app.py` runs it on rented GPUs:

```sh
pip install modal && modal setup
modal run benchmarks/modal_app.py::download                                      # once: about 82 GB of weights
GPU=A100-80GB modal run --detach benchmarks/modal_app.py --job solo --args "solo OUT chat-4b" --minutes 15
GPU=A100-80GB:2 RAM_GB=176 modal run --detach benchmarks/modal_app.py --job groups --args "groups OUT" --minutes 50
modal volume get tgs-bench solo benchmarks/results/
```

## What they do

`solo` starts each model alone, sends it to sleep and wakes it six times, and compares one answer before and after. It
also compares answers without a sleep, because some models give slightly different numbers each time
(`same_answer_without_sleep` in the results).

`groups` puts the models in two sleep groups, each with the second copies of the other. The files come from `tgs files`,
and Traefik runs with the settings of `machines/router/`. In this order: a deployment joins; a server is killed, an engine
is killed, an engine is frozen for good, an engine is frozen for 7 seconds; light and heavy traffic; and light traffic
while one of the two groups is lost and comes back.

`crowded` loses one group first. On the other one, every model then gets two requests a second, more than fit at once.

The results in `results/a100` are from one GPU, on which each group had half of the memory, with four models from 0.6 to
4 billion parameters. Larger models have not run in a group with the present rules.

`pause.py` pauses a model in the middle of its answers with vLLM's `/sleep?level=1&mode=keep` and `/wake_up`, and compares
the answers with those of a run without a pause.

A rented container has no Docker and no MIG. So both groups run in one container, a lost machine is one whose processes
are all killed, and warm slices are not covered.
