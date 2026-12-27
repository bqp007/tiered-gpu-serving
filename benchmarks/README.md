# Benchmarks

| Question | Program | Raw results |
| --- | --- | --- |
| How fast does a real model wake, and what does it hold while it sleeps? | `one_model.py` | `one_model.json` in `results/a100` and `results/h100` |
| What do clients see when a model joins, a server or a GPU fails, or many models are busy? | `sleep_groups.py` | `sleep_groups.json` in `results/2xa100` (seven models) and `results/a100` (four) |
| Does an answer go on correctly after a pause? | `pause.py` | `results/a10g/pause.json` |
| Does the whole system survive faults, with SSH, Docker and two routers? | [The simulation](../simulation/README.md) | The test output |

`summary.py` prints the tables of these files:

```sh
python benchmarks/summary.py benchmarks/results/2xa100 benchmarks/results/a100 benchmarks/results/h100 benchmarks/results/a10g
```

`results/a100/group-neighbours.json` is an older measurement: the speed of the 4B chat model alone, and beside one busy
neighbour, from the program of commit `9581257`, which had seven models in one sleep group.

## Models and traffic

The models are open ones of the sizes that product teams serve: an embedding model, a reranker, and chat models from
0.6 to 35 billion parameters. The traffic is chosen, not recorded: each model has active phases of 45 to 180 seconds
with random arrivals and a burst of up to 10 seconds, and is idle between them. `MODELS` in `common.py` has the numbers.

## Run them

On a machine with a GPU, in the image of [tgs-gpu](../gpu-proxy/README.md):

```sh
docker run --rm --gpus device=0 --shm-size 8g -v "$PWD/benchmarks:/b" -v /srv/hf-cache:/root/.cache/huggingface \
    --entrypoint python3 tgs-gpu:v1 /b/pause.py /b/results/my-gpu
```

Run `pause.py` again before you change the vLLM version. `sleep_groups.py` also needs Traefik and tini, so
`modal_app.py` runs the programs on rented GPUs. These commands repeat the published runs:

```sh
pip install modal && modal setup
modal run benchmarks/modal_app.py::download      # once: about 82 GB of weights

GPU=A100-80GB modal run --detach benchmarks/modal_app.py --job alone-a100 --minutes 60 \
    --args "one_model.py OUT embedding reranker chat-600m chat-2b chat-4b chat-26b chat-35b"
GPU='H100!' modal run --detach benchmarks/modal_app.py --job alone-h100 --minutes 45 \
    --args "one_model.py OUT chat-600m chat-4b chat-26b chat-35b"
GPU=A100-80GB RAM_GB=176 modal run --detach benchmarks/modal_app.py --job groups-a100 --minutes 50 \
    --args "sleep_groups.py OUT 100 embedding chat-600m chat-2b chat-4b"
GPU=A100-80GB:2 RAM_GB=240 modal run --detach benchmarks/modal_app.py --job groups-2xa100 --minutes 44 \
    --args "sleep_groups.py OUT 330 reranker embedding chat-600m chat-2b chat-4b chat-26b chat-35b --no-faults"
GPU=A10 modal run --detach benchmarks/modal_app.py --job pause-a10 --minutes 40 --args "pause.py OUT"

modal volume get tgs-bench alone-a100 benchmarks/results/      # and the other jobs
```

`second run` in `one_model.json` is the same command for the reranker and the 35B chat model, on another A100. With two
GPUs, each sleep group has one of its own.

## What they do

`one_model.py` starts each model alone, sends it to sleep and wakes it six times, and compares one answer before and
after. It also compares answers without a sleep, because some models give slightly different numbers each time. Of the
published runs, only the two second runs have that (`same_answer_without_sleep`).

`sleep_groups.py` puts the models in two sleep groups, each with the second copies of the other. The files come from
`tgs files`, and Traefik runs with the settings of `router/`. In this order:

1. The first model joins the others, which have traffic.
2. The same requests go straight to vLLM, and through Traefik and `tgs-gpu`.
3. A server is killed, an engine is killed, an engine is frozen for good, and an engine is frozen for 7 seconds. Not with
   `--no-faults`.
4. Four traffic runs: `light traffic`; `heavy traffic`; `light, one group lost`, in which the group comes back at half
   time; and `all busy, one group lost`, in which every model gets two requests a second, more than fit at once.

`pause.py` pauses a model in the middle of its answers with vLLM's `/sleep?level=1&mode=keep` and `/wake_up`, and
compares the answers with those of a run without a pause.

## Limits

- In `results/a100`, both groups were on one GPU, with half of its memory each, and had four models up to 4B. The run
  `all busy, one group lost` is from a start of its own, not from the end of the others.
- In `results/2xa100`, the last two runs are from a changed copy of the program that starts only one of the two groups:
  `light, one group lost all the time` and `all busy, one group lost, later version`. All runs before them used `tgs-gpu`
  with two faults, which they showed. It stopped a healthy server when vLLM closed a connection: this caused all 67 failed
  requests in `light, one group lost`. And a request could wait at a copy that was going to sleep before it was passed on,
  so with a limit of 10 s it waited up to 13 s.
- All runs are from before `tgs-gpu` refused a stream that has no first part when its accepted wait is over. In
  `all busy, one group lost, later version`, such streams of the 26B model waited up to 122 s.
- A percentile that a published file holds is the next slower request where it falls exactly between two: `p95` of 20 is
  the slowest one. `summary.py` calculates the percentiles of the traffic from the single requests.
- A rented container has no Docker and no MIG. So both groups run in one container, a lost machine is one whose
  processes are all killed, and warm slices are not covered.
