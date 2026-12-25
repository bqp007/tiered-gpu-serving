# Machines

What is installed on each machine. The control machine writes the files; you copy them with the tool that you already
use for your machines.

| Folder | On | What |
| --- | --- | --- |
| [gpu](gpu/README.md) | GPU machines | `tgs-gpu`, the program in front of the models of a GPU, and its image. [MIG slices](gpu/slices/README.md) |
| [router](router/README.md) | Two router machines | Traefik, and keepalived for the shared address |
| [monitoring](monitoring/README.md) | Your Prometheus and Grafana | What to scrape, and a dashboard |
| `tgs-machine` | GPU and router machines | The only command that `tgs` may run there |

A team that uses only sleep groups needs neither `tgs-machine` nor the SSH key.

## Prepare a GPU machine

1. Build the image, or push it once to your registry and set `image` in `company.yaml`:

   ```sh
   docker build -t tgs-gpu:v1 machines/gpu
   ```

2. Measure how fast it copies from RAM to the GPU. Use one GPU that is free:

   ```sh
   docker run --rm --gpus device=0 --entrypoint python3 tgs-gpu:v1 -c '
   import time, torch
   here = torch.empty(8 * 10**9, dtype=torch.uint8).pin_memory()
   there = here.cuda()
   began = time.time()
   there.copy_(here)
   torch.cuda.synchronize()
   print(8 / (time.time() - began), "GB/s")'
   ```

   A sleeping model wakes at this speed. Set the result as `placement.copy_gb_per_s`: the weekly report uses it to judge
   whether a model can share. From 20 GB/s on, a wake takes about as long as in our [results](../benchmarks/README.md).

3. Run `tgs files` on the control machine. It writes one folder for each machine to `out/machines/`. Copy the folder of
   this machine to `/etc/tiered-gpu-serving`. All files there must belong to root: who can change them can start any
   container. With a tool that also deletes old files, keep the two kinds of files that are made on the machine:

   ```sh
   rsync -a --no-owner --no-group --delete --exclude .env --exclude '*.copies.yaml' \
       out/machines/<machine>/ root@<machine>:/etc/tiered-gpu-serving/
   ```

   A folder has, as needed:

   | File | Content |
   | --- | --- |
   | `machine.json` | What `tgs-machine` may do here |
   | `deployments/<name>.yaml` | The compose file for the copies of a deployment |
   | `sleep-groups/<group>/` | The compose file and the settings of a sleep group |
   | `routes/<name>.yaml` | On a router: the route to the sleeping copies of a deployment |

4. For private or licensed models, put `HF_TOKEN=...` in `/etc/tiered-gpu-serving/.env`, readable by root only.

After a change of the settings, repeat step 3, one machine after the other. `tgs check --connections` names each machine
with an old `machine.json` or an old compose file of a deployment. It does not see the files of a sleep group.

## Let `tgs` start copies

`tgs apply` and the scaler reach a machine over SSH, with a key that can run one command: `tgs-machine`. They get no
shell and no access to Docker, because whoever can use the Docker socket is root on the machine.

`tgs-machine` answers five requests and prints one JSON object. It starts copies and writes routes only for the
deployments, devices and routes that `machine.json` names, and stops only copies that it started. Whoever has the key
can do that, can send those routes to any port of the GPU machines, and nothing else. So keep the key on the control
machine only.

| Request | On | What it does |
| --- | --- | --- |
| `list` | GPU machine | The copies, and the GPUs with more than 1024 MiB in use |
| `start <deployment> <device,device>` | GPU machine | Starts one copy with `docker compose up` |
| `stop <deployment> <first-device>` | GPU machine | Stops the copy that begins on this device, and returns its last log lines |
| `route <deployment> <limit> [<url> ...]` | Router machine | Writes the route to the deployment's copies |
| `config` | Both | `machine.json` and the versions of the compose files, for `tgs check --connections` |

A device is a GPU, such as `4`, or a slice of one, such as `6:0`.

Do this as root on each GPU machine and each router machine. The program needs Python 3.9 or newer, and on a
GPU machine also Docker compose and `nvidia-smi`.

1. Create the user, without a password and outside the `docker` group:

   ```sh
   useradd --create-home --shell /bin/sh tgs
   ```

2. Install the program, owned by root:

   ```sh
   install -m 0755 machines/tgs-machine /usr/local/sbin/tgs-machine
   ```

3. In `~tgs/.ssh/authorized_keys` (mode 0600, owned by `tgs`), limit the key to this one program:

   ```
   restrict,command="sudo /usr/local/sbin/tgs-machine" ssh-ed25519 AAAA... tgs
   ```

4. In `/etc/sudoers.d/tgs-machine` (mode 0440, checked with `visudo -cf`), let `tgs` run it as root:

   ```
   tgs ALL=(root) NOPASSWD: /usr/local/sbin/tgs-machine
   Defaults!/usr/local/sbin/tgs-machine env_keep += "SSH_ORIGINAL_COMMAND"
   ```

## A compose file of your own

`tgs` writes the compose file of a deployment from its record. A team that wants to keep its own file sets
`compose_file: /path/on/the/gpu/machines.yaml` in the record, and stays in the tier `dedicated`. One file serves all
copies. `tgs-machine` sets four variables for each copy:

```yaml
services:
  vllm:
    image: vllm/vllm-openai:v0.35.0
    runtime: nvidia
    environment: {NVIDIA_VISIBLE_DEVICES: "${TGS_DEVICES}"}
    ports: ["${TGS_PORT}:8000"]
    volumes: ["/srv/hf-cache:/root/.cache/huggingface"]
    # The first name is for the metrics. After it, add the names that clients send as `model` today.
    command: [Qwen/Qwen3-32B, --served-model-name, "${TGS_DEPLOYMENT}", --max-num-seqs, "24"]
    labels:                # `list` finds the copies by these four labels
      tgs.deployment: ${TGS_DEPLOYMENT}
      tgs.version: ${TGS_VERSION}
      tgs.devices: ${TGS_DEVICES}
      tgs.port: ${TGS_PORT}
```

The file runs as root, so only root may change it. Such a copy lacks `tgs-gpu`, so a frozen server whose `/health`
still answers is not noticed.

`TGS_VERSION` is the checksum of the file. When the file changes, `tgs apply` or the scaler replaces the copies one at a
time.
