# Tiered GPU serving

This repository raises the utilization of GPUs that serve models for several teams with Docker compose. Teams often hold
whole GPUs for a peak that never comes. Here, each deployment (one team's one model) gets the smallest share of a GPU
that still meets its latency target, and the GPUs that become free can do other work.

There are four parts. Each one works alone, and a deployment joins a part only when its team agrees. Everything else
keeps running as it does today.

| Part | What it does | For | To leave it |
| --- | --- | --- | --- |
| [Sleep groups](sleep-group/README.md) | Several vLLM deployments share one GPU. The busy ones are awake, the others wait in system RAM and wake for their next request. | Deployments that are idle at least half the time | Start a copy outside the group, point the copy list at it, then remove the deployment from the group |
| [Warm slices](warm-slices/README.md) | A deployment gets a fixed part of a GPU (NVIDIA MIG) with its own memory and compute. | Small models that must always answer at once | Start copies on whole GPUs, point the copy list at them, then stop the ones on the slices |
| [Scaler](#scaler) | Each minute, it starts and stops copies of a deployment between a floor and a ceiling. | Deployments that fill whole GPUs and have peaks | Remove it from `scaler.deployments`. Its copies keep serving |
| [Weekly report](#weekly-report) | It measures traffic and suggests a tier per deployment. It changes nothing. | Finding out where to start | Stop running it |

## How requests flow

![Clients send requests to Traefik, which passes each one to a sleep group, a warm slice or a dedicated copy. The scaler reads the load from Prometheus, starts and stops dedicated copies, and writes the copy list.](docs/overview.svg)

Clients call `http://<deployment>.<your domain>/v1/...` and send the deployment's name as `model`. Both stay the same
when a deployment changes tier. The copy list tells Traefik where each deployment's copies are. The
[router](router/README.md) is needed for sleep groups and for the scaler.

## Choose a tier

Ask in this order:

1. **Sleep group**, when all of these hold: it runs on vLLM, it may share GPU memory with other teams' models, it is
   idle at least half the time, one copy serves its peak, it accepts the wait for a wake, and it accepts an outage until
   its machine is back.
2. **Warm slice**, when one copy fits one GPU and its weights fill at most half of a slice.
3. **Dedicated** whole GPUs otherwise. Add the scaler when the number of copies should follow the traffic.

A wake takes about 0.3 s for 2 GB of weights and 6 s for 40 GB. These are estimates until you measure them on your GPUs.

## Start

You need Python 3.11, Docker compose, and Prometheus with vLLM's `/metrics`. The report also needs the NVIDIA DCGM
exporter.

```sh
pip install .
for name in company deployments groups; do cp config/$name.example.yaml config/$name.yaml; done
tgs check                      # "3 machines, 3 deployments: settings are valid"
tgs sleep-group small-models   # writes the files of the example group to out/
```

`company.yaml` describes your machines, GPU types, router and metric queries. `deployments.yaml` has one record per
deployment. `groups.yaml` lists the sleep groups. `tgs` refuses a file with an unknown field or a wrong value, and names
it. Git ignores the three files.

To try the parts on real machines, begin with one sleep group on one GPU: [steps](sleep-group/README.md).

## Scaler

The scaler acts only on the deployments in `scaler.deployments` and on the GPUs in each machine's `scaler_gpus`.

| Rule | Value in `company.yaml` |
| --- | --- |
| Add copies when the load reaches 70% of what the running copies can serve | `add_at_load` |
| Remove one copy when the load stays under 30% for 30 minutes | `remove_below_load`, `remove_after_minutes` |
| Never go below the floor. The scaler computes it each week from the last 14 days: at least one copy, two on different machines when no outage is accepted, enough for the lowest hour, and enough spare capacity for the fastest rise during one copy start | `placement.history_days` |
| Never go above the ceiling: the copies for the team's forecast peak | `forecast_peak_rps` in the record |
| Keep GPUs free so that the floors survive the failure of any one machine | `headroom_scope` |
| Give free GPUs in priority order; never stop a running copy for another deployment | `priority` in the record |
| Answer requests above the copies' limit with HTTP 429 | `capacity.concurrent` in the record |

First see what it would have done with your own traffic:

```sh
tgs scaler replay --days 7
```

The replay prints, per deployment, the copies held today and with the scaler, and the minutes over capacity. Traffic
that jumps within one copy start gets a high floor, so the scaler saves little for it.

To run it:

1. Set up the [router](router/README.md), and [tgs-machine](machine-helper/README.md) on the GPU and router machines.
   The scaler has no shell and no Docker access there: its SSH key can only list, start and stop known copies and write
   known copy lists.
2. Add the deployment to `scaler.deployments`. Copies that were started by hand keep serving until the scaler's own
   copies are ready.
3. Run `tgs scaler run` as a service that restarts when it ends, for example with systemd. With `mode: dry_run` it logs
   each action and takes none. With `mode: act` it acts. With `mode: pause` it stops acting at the next minute, and all
   copies keep serving.

Each action and its reason go to `actions.jsonl` in `state_dir`. When the metrics are missing, no copy stops. When a
settings file is wrong, or when no GPU machine or no Traefik instance answers, the scaler does nothing and logs why.

## Weekly report

```sh
tgs report    # writes out/report/report.md
```

The report shows the utilization of each GPU, the suggested tier of each deployment with the reason, and the GPU memory
that the move would free. A deployment whose record lacks a field is listed with the missing field. For each sleep group,
it counts the minutes in which the active members did not fit awake together.

## What is tested

| Checked | How |
| --- | --- |
| Sleep groups: turns within the GPU's memory, wake, killed server, failed wake, hung sleep, keys | Real llama-swap and the patched wrapper, with a program that stands in for vLLM |
| Copy list, HTTP 429, blocked paths, keys | Real Traefik in Docker |
| Scaler rules | A simulated fleet with random traffic and machine failures |
| `tgs-machine` | Stand-ins for Docker and `nvidia-smi` |

Not tested yet: anything on a GPU, the sleep group image, a MIG layout, and the scaler on real machines.

## Development

```sh
pip install -e . pytest
pytest                                  # fast tests; the Traefik tests run when the traefik:v3.8 image is present
TGS_BIN=<folder> pytest -m integration  # sleep groups: the folder has llama-swap and the patched vllm-wrapper
```

The [Dockerfile](sleep-group/Dockerfile) shows how to build the patched `vllm-wrapper`.
