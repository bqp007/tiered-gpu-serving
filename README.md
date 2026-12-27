# Tiered GPU serving

This repository raises the utilization of GPUs that serve models for several teams with Docker compose. Teams often hold
whole GPUs for a peak that never comes. Here, each deployment (one team's one model) gets the smallest share of a GPU
that still meets its latency target, and the GPUs that become free can do other work.

**The traffic that a team expects is always honored, and copies give way only when GPUs are short.** Each team gives its
plan: the average traffic, the size of a copy that handles it, and how many times higher the peak is. All planned copies
run from the first day. When another deployment needs a GPU and none is free, a copy that its own traffic does not need
completes its answers and stops. It starts again as soon as a GPU is free. A model shares a GPU only when its team says
so, and the report shows how little a team uses of the GPUs that it holds.

A deployment is in one of three tiers. Its record in the settings says which. To change the tier, edit the record and
run `tgs apply`: the change has no downtime. `tgs` is the command of this repository.

The [web page](https://bqp007.github.io/tiered-gpu-serving/) has an overview to present from, the design with its
reasons, a reference of the settings and endpoints, and the tests with their results.

| Tier | What it gives | For |
| --- | --- | --- |
| [Sleep group](gpu-proxy/README.md) | Several vLLM deployments share one GPU. Those in use are awake, the others wait in system RAM and wake for their next request. A second copy in another group answers when the first cannot | Deployments that are idle at least half the time, and whose team lets them share |
| [Warm slice](docs/warm-slices.md) | A fixed part of a GPU (NVIDIA MIG) with its own memory and compute | Small models that must always answer at once |
| Dedicated | Whole GPUs, for a fixed number of copies or for all planned ones while there are GPUs | Everything else |

![Clients send requests to Traefik, which passes each one to a sleep group, a warm slice or a dedicated copy. The scaler reads the load from Prometheus, starts and stops copies, and writes the routes.](docs/overview.svg)

Clients call `https://<deployment>.<your domain>/v1/...` with the key of the deployment, and with the `model` name that
they send today. All of this stays the same when the deployment changes its tier.

Every part is optional, and a deployment takes part only when its team agrees. A record without a tier is only measured.

| Part | What it does | To leave it |
| --- | --- | --- |
| [Report](controller/README.md#the-report) | Shows per team the GPUs held and how much of them is used, and suggests a tier per deployment. It changes nothing | Stop running it |
| [Sleep groups](gpu-proxy/README.md) and [warm slices](docs/warm-slices.md) | As above | Change the tier in the record, then `tgs apply` |
| [Scaler](controller/README.md#the-scaler) | Keeps the planned copies running, and moves GPUs to the deployments whose traffic needs them. A model in a sleep group has copies of its own only while it is new, or was lately too busy to share | Set `mode: pause`, or `copies` to a number |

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

Then open <http://localhost:3000/d/tiered-gpu-serving> (user `admin`, password `simulation`), raise the traffic of one
model, and watch the scaler give it the GPUs that another one does not need.

## Choose a tier

Ask in this order:

1. **Sleep group**, when all of these hold: its team lets it share a GPU with models of other teams, it runs on vLLM
   with one GPU per copy, it is idle at least half the time, and it accepts a short outage and the wait for a wake. Its
   peak is at most 70% of what one copy can serve, or the scaler may start more copies.
2. **Warm slice**, when one copy fits one GPU and its weights fill at most half of a slice.
3. **Dedicated** otherwise.

## What sharing costs

Seven open models from 0.6 to 35 billion parameters shared two A100 with 80 GB, one sleep group on each. A GPU has room
for 66 GB of awake models, and the seven need 134 GB. The traffic is synthetic. [All results](benchmarks/README.md).

| 330 seconds each | Both GPUs, light traffic | Both GPUs, heavy traffic | One GPU, light traffic | One GPU, all seven busy |
| --- | --- | --- | --- | --- |
| Requests | 937 | 1,259 | 937 | 4,618 |
| Refused or failed | 0 | 0 | 0 | 167 |
| Wait for the first token: median | 0.02 s | 0.04 s | 0.03 s | 3.5 s |
| 95th percentile | 0.09 s | 0.10 s | 4.1 s | 46 s |
| Longest, and what it was for | 4.2 s, a wake | 0.2 s, nothing | 9.0 s, a turn | 122 s, the model's own queue |

A request for an awake model starts at once. With both GPUs, a request waits only when its model is asleep: in the
light run, two wakes of the two largest models delayed four requests, and in the heavy run no request came for a
sleeping model. With one GPU, more models are busy than fit on it together, so they take turns.

In the first three runs, six of the seven models got requests. The last two have only one GPU, as after the loss of the
other one. The last run is a limit test: every model got two requests per second without a break. Six models waited 12 s
at most. The 26B model got more than it could answer, and its requests queued inside its server for up to 122 s. Since
this run, `tgs-gpu` refuses a stream that has no first part when its accepted wait is over. That is not yet measured on
a GPU.

The faults were tested with four models up to 4B, in two groups on one A100.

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
tgs check     # refuses mistakes, and shows what the settings mean: look at the units
tgs files     # writes one folder for each machine to out/machines/
```

| File | Content | Whose |
| --- | --- | --- |
| [`company.yaml`](settings/company.example.yaml) | Machines, GPU types, sleep groups, routers, Prometheus, the scaler's rules | The operators' |
| [`deployments.yaml`](settings/deployments.example.yaml) | One record per deployment | Each team's record |

Git ignores your two files. Then [install](docs/install.md) the programs on the machines, and use the
[controller](controller/README.md) to change a tier or to start the scaler.

### Connections, keys and ports

![Clients reach the routers on port 443 or 80. The routers reach the copies on the GPU machines. The control machine reaches all machines by SSH with a key that can only run tgs-machine, and Prometheus with a token if it asks for one.](docs/connections.svg)

| Question | Answer |
| --- | --- |
| Which credentials exist? | One [key per deployment](router/README.md#keys) for its clients, made by `tgs files`. One SSH key for `tgs`, limited to [six requests](docs/install.md#let-tgs-start-copies). Optional: a Prometheus token, `HF_TOKEN` for private models |
| Who can reach Docker? | Root on each machine, as today. Nothing here uses the Docker socket over the network |
| Can a team call only its own model? | Yes. `tgs-gpu` checks the key in front of each copy. The keys are in one file on the control machine, and the GPU machines have only their hashes. There is no database |
| Does it fit our gateway, HTTPS, Prometheus and Grafana? | Yes: [HTTPS](router/README.md#https), [gateway](router/README.md#access), [monitoring](monitoring/README.md). It brings a [Grafana dashboard](monitoring/dashboard.json) |
| How do I find a missing port or permission before go-live? | `tgs check --connections` tries the connections of the control machine, and those of the routers to the sleep groups, and names what is missing |

## How it is tested

| Check | What is real in it | Time |
| --- | --- | --- |
| 312 fast tests | The rules, and every file and command that they produce | 30 s |
| 47 tests with real programs | `tgs-gpu` with Go's race detector, Traefik, processes and ports | 5 minutes |
| [30 scenarios in the simulation](simulation/README.md#the-scenarios) | Docker, SSH, sudo, two Traefik instances, Prometheus, Grafana, and faults on all of them | 1 hour |
| [GPU benchmark](benchmarks/README.md) | vLLM 0.35.0 with open models on A10, A100 and H100 | 5 to 50 minutes for each program |

Not tested: warm slices on a real GPU, the scaler with real models, and two GPU machines with a real network between
them. The loss of a GPU under traffic is not repeated with models above 4 billion parameters: in the only run, 67 of 937
requests failed because of a fault in `tgs-gpu` that is corrected now.

## Limitations

- **vLLM only.** `tgs` starts, puts to sleep, scales and repairs vLLM servers, because it relies on vLLM's sleep mode
  and metrics. A model on another engine stays on GPUs of its own, run by its team as today. The report can list it.
- **A sleep group protects memory, not speed.** Models that are awake together share the compute of the GPU.
- **Plain HTTP between the routers and the GPU machines.** This network must be private.
- **A team's own compose file has no `tgs-gpu` in front.** Its server [checks its own key and has no limit for full
  copies](docs/install.md#a-compose-file-of-your-own).

## Work on it

```sh
pip install -e . --group dev            # needs pip 25.1 or newer
python3 -m pytest -m 'not integration'  # the fast tests
./check.sh                              # before a commit: linters, all but the simulation. Needs Go, Docker
```

GitHub runs `check.sh` for each pull request. A change reaches `main` only through a pull request that passes it and
that the owner approves.

A change keeps these rules:

- A file, a setting or a test stays when you can say what breaks without it.
- Each concept has one name, and each rule, path and setting one place.
- A test names a failure that no other test catches. Tests are beside the code that they test.
