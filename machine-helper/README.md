# tgs-machine

`tgs-machine` is the only command that the scaler's SSH key can run on a GPU machine or a router machine. The scaler
gets no shell and no access to Docker, because whoever can use the Docker socket is root on the machine.

It answers five requests, for the deployments, GPUs and routes that `machine.json` names, and prints one JSON object.
Whoever has the key can start and stop those copies and change those copy lists, and nothing else.

| Request | On | What it does |
| --- | --- | --- |
| `list` | GPU machine | The copies, and the GPUs with more than 1024 MiB in use |
| `start <deployment> <gpu,gpu>` | GPU machine | Starts one copy with `docker compose up` |
| `stop <deployment> <first-gpu>` | GPU machine | Stops the copy that begins on this GPU |
| `route <deployment> <limit> [<url> ...]` | Router machine | Writes the deployment's copy list for Traefik |
| `config` | Both | `machine.json`, for `tgs check --connections` |

## Install

Do this as root on each machine. The program needs Python 3.9 or newer and nothing else.

1. Create the user, without a password and outside the `docker` group:

   ```sh
   useradd --create-home --shell /bin/sh tgs
   ```

2. Install the program and its settings, owned by root:

   ```sh
   install -m 0755 tgs-machine /usr/local/sbin/tgs-machine
   install -d /etc/tiered-gpu-serving
   install -m 0600 machine.json /etc/tiered-gpu-serving/machine.json
   ```

3. In `~tgs/.ssh/authorized_keys` (mode 0600, owned by `tgs`), limit the scaler's key to this one program:

   ```
   restrict,command="sudo /usr/local/sbin/tgs-machine" ssh-ed25519 AAAA... tgs-scaler
   ```

4. In `/etc/sudoers.d/tgs-machine` (mode 0440, checked with `visudo -cf`), let `tgs` run it as root:

   ```
   tgs ALL=(root) NOPASSWD: /usr/local/sbin/tgs-machine
   Defaults!/usr/local/sbin/tgs-machine env_keep += "SSH_ORIGINAL_COMMAND"
   ```

Then, on the scaler's machine, `tgs check --connections` tries every machine and names what is missing.

## machine.json

[machine.example.json](machine.example.json) has the fields of both roles. A machine needs only those of its own.

| Field | Role | Meaning |
| --- | --- | --- |
| `gpus` | GPU machine | The GPUs that `start` accepts |
| `first_port` | GPU machine | A copy listens on `first_port` plus its first GPU: 9000 for GPU 0, 9001 for GPU 1 |
| `compose_files` | GPU machine | Deployment and its compose file, owned by root |
| `route_dir` | Router machine | The folder that Traefik watches |
| `domain` | Router machine | `router.domain` of `company.yaml` |
| `routes` | Router machine | The deployments whose copy list may change |
| `backends` | Router machine | The GPU machines that a copy list may point to |

## The compose file of a deployment

One file serves all copies of a deployment. `tgs-machine` sets `TGS_DEPLOYMENT`, `TGS_VERSION`, `TGS_GPUS` and
`TGS_PORT` for each copy:

```yaml
services:
  vllm:
    image: vllm/vllm-openai:v0.35.0
    restart: "no"          # only the scaler starts and stops copies
    runtime: nvidia
    network_mode: host
    environment:
      NVIDIA_VISIBLE_DEVICES: ${TGS_GPUS}
      HF_TOKEN: ${HF_TOKEN:-}
    volumes: ["/srv/hf-cache:/root/.cache/huggingface"]
    command: [Qwen/Qwen3-32B, --served-model-name, "${TGS_DEPLOYMENT}", --port, "${TGS_PORT}", --max-num-seqs, "24"]
    labels:                # `list` finds the copies by these four labels
      tgs.deployment: ${TGS_DEPLOYMENT}
      tgs.version: ${TGS_VERSION}
      tgs.gpus: ${TGS_GPUS}
      tgs.port: ${TGS_PORT}
```

**To release a new model or new flags, change this file on every GPU machine.** `TGS_VERSION` is the file's checksum, so
the scaler sees which copies are old and replaces them one at a time. A new version that does not start never replaces a
running copy. The change needs one free GPU for the time of a copy start.

A secret such as `HF_TOKEN` goes into `.env` beside the compose file, readable by root only.
