# The simulation

The whole design on one computer, without a GPU. Use it to see how the parts work together, to try a change, or to
show it to someone.

![Users call one address, which two Traefik instances share. Behind it are two GPU machines, whose copies the scaler starts and stops, and two GPU machines with a sleep group each, which hold each other's second copies. Prometheus and Grafana watch all of them.](../docs/simulation.svg)

| Real | Stand-in |
| --- | --- |
| `tgs` with its scaler, and the files that it writes, `tgs-machine`, `tgs-gpu`, SSH and sudo, Docker compose, Traefik, keepalived, Prometheus, Grafana | vLLM (same paths, metrics and sleep calls, no model), `nvidia-smi`, the DCGM exporter |

It needs Docker with 4 GB of memory. The first start downloads about 1 GB of images.

```sh
docker compose -f simulation/compose.yaml up --build -d
open http://localhost:3000/d/tiered-gpu-serving           # Grafana: user admin, password simulation
docker compose -f simulation/compose.yaml logs -f scaler         # what the scaler does, and why
```

If another program has port 3000 or 9090, set `GRAFANA_PORT` or `PROMETHEUS_PORT` to a free one for the first command.

## Try it

On Linux, run `sudo chown -R $USER simulation/state` first: Docker creates that folder as root.

| Do this | Then watch |
| --- | --- |
| `echo '{"docs-large": 10}' > simulation/state/traffic.json` | `docs-large` gets two of the four GPUs of `chat-large`, whose traffic does not need them |
| `echo '{"chat-large": 10, "docs-large": 0.5}' > simulation/state/traffic.json` | `chat-large` gets them back, once `docs-large` has been quiet for three minutes |
| `echo '{"chat-small": 0.3, "docs-writer": 0.3, "search-rerank": 0.3}' > simulation/state/traffic.json` | In the sleep groups, three models take turns on two GPUs |
| In `simulation/state/settings/deployments.yaml`, set `tier: dedicated` for `chat-small`, then `docker compose -f simulation/compose.yaml exec scaler tgs apply chat-small` | It gets a GPU of its own while its requests go on |
| `docker compose -f simulation/compose.yaml kill gpu-b`, later `up -d` | The copies on `gpu-a` answer. When the machine is back, each of its GPUs gets a planned copy again |
| `docker compose -f simulation/compose.yaml kill gpu-c`, later `up -d` | `gpu-d` answers for all three models |
| Set `mode: pause` in `simulation/state/settings/company.yaml` | The scaler stops acting, and everything keeps serving |

Remove everything with `docker compose -f simulation/compose.yaml down -v --rmi local`, and delete `simulation/state`,
which holds your changed settings and the log of the requests. Do this also before you try a change of the code: a
running simulation keeps the programs that it started with.

## The scenarios

```sh
pip install -e . --group dev    # needs pip 25.1 or newer
pytest -s -p no:cacheprovider --rootdir simulation simulation/test_sleep_group.py    # 8 minutes
pytest -s -p no:cacheprovider --rootdir simulation simulation/test_tiers.py          # 12 minutes
pytest -s -p no:cacheprovider --rootdir simulation simulation/test_scaler.py         # 24 minutes
pytest -s -p no:cacheprovider --rootdir simulation simulation/test_failures.py       # 19 minutes
```

On GitHub, they run at the same time and without your computer: under Actions, choose `simulation`, then `Run
workflow`. Each file gets a simulation of its own there. To run only what a change touches, name one file or one
scenario, such as `test_failures.py::test_a_crashed_copy_is_replaced`.

The scenarios run at the real pace of the scaler and its waits, so they take long. Each scenario changes the
simulation as an operator or a fault would, and checks what users get. Start them on a fresh simulation. Each file
name says what the scenarios are about; `simulation/machine/copy-files` stands for the tool that brings the files of
`tgs files` to a machine.
