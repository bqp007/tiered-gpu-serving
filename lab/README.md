# The lab

The whole design on one computer, without a GPU. Use it to see how the parts work together, to try a change, or to
show it to someone.

![Users call one address, which two Traefik instances share. Behind it are two GPU machines, whose copies the scaler starts and stops, and two GPU machines with a sleep group each, which hold each other's second copies. Prometheus and Grafana watch all of them.](../docs/lab.svg)

| Real | Stand-in |
| --- | --- |
| `tgs` with its scaler, and the files that it writes, `tgs-machine`, `tgs-gpu`, SSH and sudo, Docker compose, Traefik, keepalived, Prometheus, Grafana | vLLM (same paths, metrics and sleep calls, no model), `nvidia-smi`, the DCGM exporter |

It needs Docker with 4 GB of memory. The first start downloads about 1 GB of images.

```sh
docker compose -f lab/compose.yaml up --build -d
open http://localhost:3000/d/tiered-gpu-serving           # Grafana: user admin, password lab
docker compose -f lab/compose.yaml logs -f scaler         # what the scaler does, and why
```

If another program has port 3000 or 9090, set `GRAFANA_PORT` or `PROMETHEUS_PORT` to a free one for the first command.

## Try it

On Linux, run `sudo chown -R $USER lab/state` first: Docker creates that folder as root.

| Do this | Then watch |
| --- | --- |
| `echo '{"chat-large": 10}' > lab/state/traffic.json` | The scaler goes from two copies to four in about four minutes |
| `echo '{"chat-large": 1, "chat-small": 0.3, "docs-writer": 0.3, "search-rerank": 0.3}' > lab/state/traffic.json` | It goes back to two after a few minutes. In the sleep groups, three models take turns on two GPUs |
| In `lab/state/config/deployments.yaml`, set `tier: dedicated` for `chat-small`, then `docker compose -f lab/compose.yaml exec scaler tgs apply chat-small` | It gets a GPU of its own while its requests go on |
| `docker compose -f lab/compose.yaml kill gpu-b` | The copies move to `gpu-a` |
| `docker compose -f lab/compose.yaml kill gpu-c`, later `up -d` | `gpu-d` answers for all three models |
| Set `mode: pause` in `lab/state/config/company.yaml` | The scaler stops acting, and everything keeps serving |

Remove everything with `docker compose -f lab/compose.yaml down -v --rmi local`, and delete `lab/state`, which holds
your changed settings and the log of the requests. Do this also before you try a change of the code: a running lab keeps
the programs that it started with.

## The scenarios

```sh
pip install pytest
pytest -s -p no:cacheprovider --rootdir lab lab/test_sleep_group.py    # 7 minutes
pytest -s -p no:cacheprovider --rootdir lab lab/test_tiers.py          # 7 minutes
pytest -s -p no:cacheprovider --rootdir lab lab/test_scaler.py         # 90 minutes: the scaler acts once a minute
```

Each one changes the lab as an operator or a fault would, and checks what users get. Start them on a fresh lab. Each
file name says what the scenarios are about; `lab/machine/copy-files` stands for the tool that brings the files of
`tgs files` to a machine.
