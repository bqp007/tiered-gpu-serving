# Tiered GPU serving

This repository raises the utilization of GPUs that serve models for several teams with Docker compose. Teams often hold
whole GPUs for a peak that never comes. Here, each deployment (one team's one model) gets the smallest share of a GPU
that still meets its latency target, and the GPUs that become free can do other work.

A deployment is in one of three tiers. Its record in the settings says which. To change the tier, edit the record and
run `tgs apply`: the change has no downtime. `tgs` is the command of this repository.

The [web page](https://bqp007.github.io/tiered-gpu-serving/) has the design with its reasons, a reference of the
settings and endpoints, and the tests with their results.

| Tier | What it gives | For |
| --- | --- | --- |
| [Sleep group](gpu-proxy/README.md) | Several vLLM deployments share one GPU. Those in use are awake, the others wait in system RAM and wake for their next request. A second copy in another group answers when the first cannot | Deployments that are idle at least half the time |
| [Warm slice](docs/warm-slices.md) | A fixed part of a GPU (NVIDIA MIG) with its own memory and compute | Small models that must always answer at once |
| Dedicated | Whole GPUs, a fixed number of copies or as many as the traffic needs | Everything else |

![Clients send requests to Traefik, which passes each one to a sleep group, a warm slice or a dedicated copy. The scaler reads the load from Prometheus, starts and stops copies, and writes the routes.](docs/overview.svg)

Clients call `http://<deployment>.<your domain>/v1/...`, with the `model` name that they send today. Both stay the same
when a deployment changes its tier.

Every part is optional, and a deployment takes part only when its team agrees. A record without a tier is only measured.

| Part | What it does | To leave it |
| --- | --- | --- |
| [Report](controller/README.md#the-report) | Measures traffic and suggests a tier per deployment. It changes nothing | Stop running it |
| [Sleep groups](gpu-proxy/README.md) and [warm slices](docs/warm-slices.md) | As above | Change the tier in the record, then `tgs apply` |
| [Scaler](controller/README.md#the-scaler) | Each minute, follows the traffic with the number of copies, never above the forecast peak. Lends a free GPU to a sleep-group deployment that is too busy to share | Set `mode: pause`, or `copies` to a number |

It is not tied to one GPU type: a type is a name and a memory size in the settings. Sleep groups run on any NVIDIA GPU
that runs vLLM. Warm slices need a GPU with
[MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html). The tests so far ran on A10, A100
and H100.

## What is in each folder

| Folder | What it does |
| --- | --- |
| [`controller/`](controller/README.md) | Decides which model gets which GPU, and starts and stops copies: the command `tgs` |
| [`gpu-proxy/`](gpu-proxy/README.md) | Stands in front of one GPU, and wakes a model for its request: the program `tgs-gpu` |
| [`router/`](router/README.md) | Sends each request to a copy: Traefik on two machines with one address |
| [`monitoring/`](monitoring/README.md) | A Grafana dashboard, and what Prometheus reads |
| [`settings/`](settings) | Examples of the files that you fill in |
| [`simulation/`](simulation/README.md) | Runs and tests the whole system on one computer, without a GPU |
| [`benchmarks/`](benchmarks/README.md) | Measures the speed on real GPUs, and keeps the results |
| [`docs/`](docs) | The web page, the drawings, and how to [install](docs/install.md) all of this on your machines |

## Try it without a GPU

The [simulation](simulation/README.md) runs the whole design on one computer with Docker. Only the models and the GPUs
are stand-ins.

```sh
docker compose -f simulation/compose.yaml up --build -d
```

Then open <http://localhost:3000/d/tiered-gpu-serving> (user `admin`, password `simulation`), raise the traffic, and
watch the scaler add copies.

## Choose a tier

Ask in this order:

1. **Sleep group**, when all of these hold: it runs on vLLM with one GPU per copy, it may share GPU memory with other
   teams' models, it is idle at least half the time, its peak is below 70% of what one copy can serve, and it accepts a
   short outage and the wait for a wake.
2. **Warm slice**, when one copy fits one GPU and its weights fill at most half of a slice.
3. **Dedicated** otherwise.

## What sharing costs

Four open models from 0.6 to 4 billion parameters shared one A100 with 80 GB, in two sleep groups with half of the GPU
each. A group has room for 32 GB of awake models, and the four need 43 GB. The traffic is synthetic.
[All results](benchmarks/README.md).

| 100 seconds each | Light traffic | Heavy traffic | Light, one group lost | All busy, one group lost |
| --- | --- | --- | --- | --- |
| Requests | 133 | 201 | 133 | 800 |
| Refused or failed | 0 | 0 | 0 | 0 |
| Wait for the first token: median | 0.02 s | 0.04 s | 0.02 s | 0.73 s |
| 95th percentile | 0.04 s | 0.07 s | 0.05 s | 2.56 s |
| Longest | 0.05 s | 0.90 s | 1.01 s | 3.64 s |

In the first three runs, three of the four models got requests, and only two requests had to wait for a wake. In the
third one, a group was lost for 38 seconds, in which only a model of the other group got requests. The last run is the
hard case: every model got two requests per second, so busy models paused 90 times, and a running answer stopped for up
to 3.2 s.

| Fault, at two requests per second | Requests that failed | Longest wait | The copy answers again after |
| --- | --- | --- | --- |
| The server is killed | 0 of 95 | 0.2 s | 36 s |
| Its engine process is killed | 0 of 104 | 1.5 s | 40 s |
| Its engine freezes | 0 of 112 | 4.4 s | 41 s |

A wake copies the weights from RAM to the GPU: 0.1 s for a model with 0.6 billion parameters, 1.7 s for one with 35
billion, on an A100 with no other work. A cold start of these models took 77 to 249 s.

## Set it up

![Four steps: look with the report, two sleep groups, warm slices, the scaler. Each needs only configuration, can be the last one, and can be undone.](docs/steps.svg)

You need Python 3.11, Docker compose, and Prometheus with vLLM's metrics. The report also needs the NVIDIA DCGM
exporter.

```sh
pip install .
for name in company deployments; do cp settings/$name.example.yaml settings/$name.yaml; done
tgs check     # "4 machines, 4 deployments, 2 sleep groups: settings are valid"
tgs files     # writes one folder for each machine to out/machines/
```

| File | Content | Whose |
| --- | --- | --- |
| [`company.yaml`](settings/company.example.yaml) | Machines, GPU types, sleep groups, routers, Prometheus, the scaler's rules | The operators' |
| [`deployments.yaml`](settings/deployments.example.yaml) | One record per deployment | Each team's record |

Git ignores your two files. Then [install](docs/install.md) the programs on the machines, and use the
[controller](controller/README.md) to change a tier or to start the scaler.

### Connections, keys and ports

![Clients reach the routers on port 80. The routers reach the copies on the GPU machines. The control machine reaches all machines by SSH with a key that can only run tgs-machine, and Prometheus with a token if it asks for one.](docs/connections.svg)

| Question | Answer |
| --- | --- |
| Which credentials exist? | One SSH key for `tgs`, limited to [five requests](docs/install.md#let-tgs-start-copies). One key per deployment in sleep groups, made by `tgs files`. Optional: a Prometheus token, `HF_TOKEN` for private models |
| Who can reach Docker? | Root on each machine, as today. Nothing here uses the Docker socket over the network |
| Do clients need a key? | No, unless [you want one](router/README.md#access) |
| Does it fit our gateway, HTTPS, Prometheus and Grafana? | Yes: [router](router/README.md#access), [monitoring](monitoring/README.md). It brings a [Grafana dashboard](monitoring/dashboard.json) |
| How do I find a missing port or permission before go-live? | `tgs check --connections` tries the connections of the control machine, and those of the routers to the sleep groups, and names what is missing |

## How it is tested

| Check | What is real in it | Time |
| --- | --- | --- |
| 235 fast tests | The rules, and every file and command that they produce | 20 s |
| 35 tests with real programs | `tgs-gpu` with Go's race detector, Traefik, processes and ports | 5 minutes |
| [29 scenarios in the simulation](simulation/README.md#the-scenarios) | Docker, SSH, sudo, two Traefik instances, Prometheus, Grafana, and faults on all of them | 1 h 45 min |
| [GPU benchmark](benchmarks/README.md) | vLLM 0.35.0 with open models on A10, A100 and H100 | 5 to 50 minutes for each program |

Not tested: warm slices on a real GPU, the scaler with real models, two GPU machines with a real network between them,
and models above 4 billion parameters in a sleep group with the present rules.

## Work on it

```sh
pip install -e . --group dev            # needs pip 25.1 or newer
python3 -m pytest -m 'not integration'  # the fast tests
./check.sh                              # before a commit: linters, all but the simulation. Needs Go, Docker
```

GitHub runs `check.sh` for each pull request. A change reaches `main` only through a pull request that passes it and that
the owner approves.

A change keeps these rules:

- A file, a setting or a test stays when you can say what breaks without it.
- Each concept has one name, and each rule, path and setting one place.
- A test names a failure that no other test catches. Tests are beside the code that they test.
