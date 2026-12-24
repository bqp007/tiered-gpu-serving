# The lab

The whole design on one computer, without a GPU. Use it to see how the parts work together, to try a change, or to
show it to someone.

![Users call one address, which two Traefik instances share. Behind it are two GPU machines, whose copies the scaler starts and stops, and one sleep group. Prometheus and Grafana watch all of them.](../docs/lab.svg)

| Real | Stand-in |
| --- | --- |
| The scaler, `tgs-machine`, SSH and sudo, Docker compose, Traefik, keepalived, llama-swap, `member`, Prometheus, Grafana | vLLM (same paths, metrics and sleep calls, no model), `nvidia-smi`, the DCGM exporter |

It needs Docker with 4 GB of memory. The first start downloads about 1 GB of images.

```sh
docker compose -f lab/compose.yaml up --build -d
open http://localhost:3000/d/tiered-gpu-serving           # Grafana: user admin, password lab
docker compose -f lab/compose.yaml logs -f scaler         # what the scaler does, and why
```

## Try it

| Do this | Then watch |
| --- | --- |
| `echo '{"chat-large": 10}' > lab/state/traffic.json` | The scaler goes from two copies to four in about four minutes |
| `echo '{"chat-large": 1, "chat-small": 0.3, "docs-writer": 0.3, "search-rerank": 0.3}' > lab/state/traffic.json` | It goes back to two after a few minutes. In the sleep group, three models take turns on one GPU |
| `docker compose -f lab/compose.yaml kill gpu-b` | The copies move to `gpu-a` |
| Set `mode: pause` in `lab/state/config/company.yaml` | The scaler stops acting, and everything keeps serving |

Remove everything with `docker compose -f lab/compose.yaml down -v --rmi local`.

## The scenarios

```sh
pip install pytest
pytest -s -p no:cacheprovider --rootdir lab lab/test_sleep_group.py    # 3 minutes
pytest -s -p no:cacheprovider --rootdir lab lab/test_scaler.py         # 75 minutes: the scaler acts once a minute
```

Each one changes the lab as an operator or a fault would, and checks what users get. Start them on a fresh lab.
