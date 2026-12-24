# Tiered GPU serving

This repository raises the utilization of GPUs that serve models for several teams with Docker compose. Teams often hold
whole GPUs for a peak that never comes. Here, each deployment (one team's one model) gets the smallest share of a GPU
that still meets its latency target, and the GPUs that become free can do other work.

There are four parts. Each one works alone, and a deployment joins a part only when its team agrees. Everything else
keeps running as it does today.

| Part | What it does | For | To leave it |
| --- | --- | --- | --- |
| [Sleep groups](sleep-group/README.md) | Several vLLM deployments share one GPU. The busy ones are awake, the others wait in system RAM and wake for their next request | Deployments that are idle at least half the time | Start a copy outside the group, point the copy list at it, then remove the deployment from the group |
| [Warm slices](warm-slices/README.md) | A deployment gets a fixed part of a GPU (NVIDIA MIG) with its own memory and compute | Small models that must always answer at once | Start copies on whole GPUs, point the copy list at them, then stop the ones on the slices |
| [Scaler](scaler/README.md) | Each minute, it starts and stops copies of a deployment between a floor and a ceiling | Deployments that fill whole GPUs and have peaks | Remove it from `scaler.deployments`. Its copies keep serving |
| [Weekly report](#weekly-report) | It measures traffic and suggests a tier per deployment. It changes nothing | Finding out where to start | Stop running it |

![Clients send requests to Traefik, which passes each one to a sleep group, a warm slice or a dedicated copy. The scaler reads the load from Prometheus, starts and stops dedicated copies, and writes the copy list.](docs/overview.svg)

Clients call `http://<deployment>.<your domain>/v1/...` and send the deployment's name as `model`. Both stay the same
when a deployment changes tier. The copy list tells Traefik where each deployment's copies are. The
[router](router/README.md) is needed for sleep groups and for the scaler.

## Try it without a GPU

The [lab](lab/README.md) runs the whole design on one computer with Docker. Only the models and the GPUs are stand-ins.

```sh
docker compose -f lab/compose.yaml up --build -d
```

Then open <http://localhost:3000/d/tiered-gpu-serving> (user `admin`, password `lab`), raise the traffic, and watch the
scaler add copies. The same lab runs the failure scenarios of this repository.

## Choose a tier

Ask in this order:

1. **Sleep group**, when all of these hold: it runs on vLLM, it may share GPU memory with other teams' models, it is
   idle at least half the time, one copy serves its peak, it accepts the wait for a wake, and it accepts an outage until
   its machine is back.
2. **Warm slice**, when one copy fits one GPU and its weights fill at most half of a slice.
3. **Dedicated** whole GPUs otherwise. Add the scaler when the number of copies should follow the traffic.

## What sharing costs

Seven open models from 0.6 to 35 billion parameters shared one A100 with 80 GB as a sleep group. Their memory limits
add up to 134 GB. The traffic is synthetic. [All results](benchmarks/README.md).

| | Light traffic, 25 minutes | Heavy traffic, 15 minutes |
| --- | --- | --- |
| Requests | 2,271, none failed | 3,866, none failed |
| Requests that found their model awake | 92% | 64% |
| Requests that waited 0.3 s or more for the first token | 12% | 52% |
| First token, model awake (median) | 0.03 s | 0.06 s |
| First token, model asleep (median) | 4.4 s | 3.3 s |
| Longest wait for a first token | 9.4 s | 14.7 s |
| Time in which the active models did not fit the GPU together | 2 minutes | 10 minutes |

Nearly all requests that find their model asleep come in the minutes of the last row. In the rest of the light run, 1%
of the requests found their model asleep, and waited 3.2 s at most. So members that are busy at the same time must fit
on the GPU together. A cold start of these models took 77 to 240 s on the same GPU.

## Set it up

![Four steps: look with the weekly report, one sleep group, warm slices, the scaler. Each needs only configuration, can be the last one, and can be undone.](docs/steps.svg)

You need Python 3.11, Docker compose, and Prometheus with vLLM's metrics. The report also needs the NVIDIA DCGM
exporter.

```sh
pip install .
for name in company deployments groups; do cp config/$name.example.yaml config/$name.yaml; done
tgs check                      # "3 machines, 3 deployments, 1 sleep groups: settings are valid"
tgs sleep-group small-models   # writes the files of the example group to out/
```

| File | Content |
| --- | --- |
| [`company.yaml`](config/company.example.yaml) | Machines, GPU types, router, Prometheus and its queries, the scaler's rules |
| [`deployments.yaml`](config/deployments.example.yaml) | One record per deployment |
| [`groups.yaml`](config/groups.example.yaml) | The sleep groups |

`tgs` refuses a file with an unknown field or a wrong value, and names it. Git ignores the three files.

### Connections, keys and ports

![Clients reach the routers on port 80. The routers reach the copies and the sleep groups. The scaler reaches the machines by SSH with a key that can only run tgs-machine, and Prometheus with a token if it asks for one.](docs/connections.svg)

| Question | Answer |
| --- | --- |
| Which credentials exist? | One SSH key for the scaler, limited to [five requests](machine-helper/README.md). One key per member of a sleep group, made by `tgs sleep-group`. Optional: a Prometheus token, `HF_TOKEN` for private models |
| Who can reach Docker? | Root on each machine, as today. Nothing here uses the Docker socket over the network |
| Do clients need a key? | No, unless [you want one](router/README.md#access) |
| Does it fit our gateway, HTTPS, Prometheus and Grafana? | Yes: [router](router/README.md#access), [monitoring](monitoring/README.md). It brings a [Grafana dashboard](monitoring/dashboard.json) |
| How do I find a missing port or permission before go-live? | `tgs check --connections` tries each connection and names what is missing |

## Weekly report

```sh
tgs report    # writes out/report/report.md
```

The report shows the utilization of each GPU, the suggested tier of each deployment with the reason, and the GPU memory
that the move would free. A deployment whose record lacks a field is listed with the missing field. For each sleep
group, it counts the minutes in which the active members did not fit awake together. It only reads Prometheus, and no
other part needs it.

## How it is tested

| Check | What is real in it | Time |
| --- | --- | --- |
| 148 fast tests | The rules, and every file and command that they produce | 6 s |
| 14 tests with real tools | llama-swap, `member`, Traefik, processes and ports | 40 s side by side |
| [23 lab scenarios](lab/README.md#the-scenarios) | Docker, SSH, sudo, two Traefik instances, Prometheus, Grafana, and faults on all of them | 75 minutes |
| [GPU benchmark](benchmarks/README.md) | vLLM 0.35.0 with seven open models on an A100 and an H100 | 75 minutes for a group |

Not tested: warm slices on a real GPU, and the scaler with real models.

## Development

```sh
pip install -e . pytest
pytest                                  # fast tests, and the Traefik tests when the traefik:v3.8.3 image is present
TGS_BIN=<folder> pytest -m integration  # sleep groups: the folder has llama-swap and the built sleep-group/member.go
```
