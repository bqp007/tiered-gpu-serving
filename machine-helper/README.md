# tgs-machine

`tgs-machine` is the only command the scaler's SSH key may run on a GPU machine or a router machine. It reads a
request from `SSH_ORIGINAL_COMMAND`, checks it against a root-owned configuration file, performs it without a shell,
and prints one JSON object on stdout. Errors go to stderr and exit with code 1.

It exists so the scaler does not need Docker socket access: anyone who can talk to the Docker socket can start a
privileged container and so has root on the machine. The scaler's user `tgs` may only ask for the operations below,
with the deployments, GPUs, ports and route names listed in `/etc/tiered-gpu-serving/machine.json`:

- `list` gives the running and stopped copies and the GPUs with more than 1024 MiB in use.
- `start <deployment> <number> <gpu,gpu> <port>` starts one copy with Docker Compose.
- `stop <deployment> <number>` stops one copy with Docker Compose.
- `route <deployment> <limit> <url> [<url> ...]` writes the deployment's copy list for Traefik.

## Install

Do these steps as root on each machine. `tgs-machine` needs only Python 3.9 or newer; it imports nothing outside
the standard library.

1. Create the unprivileged user `tgs` if it does not exist. Do not add it to the `docker` group.
2. Install the script root-owned and executable:

   ```sh
   sudo install -o root -g root -m 0755 machine-helper/tgs-machine /usr/local/sbin/tgs-machine
   ```

3. Install the configuration root-owned, readable only by root and the helper:

   ```sh
   sudo install -d -o root -g root -m 0755 /etc/tiered-gpu-serving
   sudo install -o root -g root -m 0600 machine.json /etc/tiered-gpu-serving/machine.json
   ```

4. Allow only the scaler's SSH key to run the helper. In `~tgs/.ssh/authorized_keys` (owned by `tgs`, mode 0600,
   directory `~tgs/.ssh` mode 0700) add one line:

   ```
   restrict,command="sudo /usr/local/sbin/tgs-machine" ssh-ed25519 AAAA... tgs-scaler
   ```

5. Let `tgs` run the helper as root without a password and keep the request string across `sudo`. Put this in
   `/etc/sudoers.d/tgs-machine` (owned by root, mode 0440), checked with `sudo visudo -cf /etc/sudoers.d/tgs-machine`:

   ```
   tgs ALL=(root) NOPASSWD: /usr/local/sbin/tgs-machine
   Defaults!/usr/local/sbin/tgs-machine env_keep += "SSH_ORIGINAL_COMMAND"
   ```

6. Write `/etc/tiered-gpu-serving/machine.json` for the role of this machine, as shown below. The helper refuses
   every request that asks for a deployment, GPU, port or route not named in this file.

Test from the scaler machine with `ssh tgs@<machine> list`.

### GPU machine

A GPU machine has the first three keys in `machine.json`:

```json
{
  "gpus": [0, 1, 2, 3],
  "ports": [9000, 9099],
  "compose_files": {
    "chat-large": "/srv/models/chat-large/compose.yaml"
  }
}
```

It also needs:

- Docker Engine with the Compose plugin, working as root (`docker ps` and `docker compose version`).
- NVIDIA Container Toolkit, with `nvidia-smi` on root's `PATH` and the `nvidia` runtime registered in Docker.
- One directory per configured deployment, for example `/srv/models/chat-large/`, containing `compose.yaml`. Keep
  these files and directories owned by root and not writable by `tgs`, so the request cannot change what root runs.
- The GPU numbers listed in `gpus` are the only ones `start` accepts. The two numbers in `ports` are the inclusive
  allowed port range.

### Router machine

A router machine has the last four keys in `machine.json`:

```json
{
  "route_dir": "/etc/traefik/routes",
  "domain": "models.internal",
  "routes": ["chat-large"],
  "backends": ["gpu-a.internal", "gpu-b.internal"]
}
```

`routes` lists the deployments whose copy list may be written, `backends` the machines that a copy list may point to.
`domain` is `router.domain` of `company.yaml`. The helper builds the file itself from the request and writes it in one
step, with mode 0600. `route_dir` must be the folder that Traefik watches ([router](../router/README.md)), writable by
root only. No Docker or `nvidia-smi` is needed on the router.

## Compose file for a deployment

One deployment has one Compose file at the path set in `compose_files`. The helper runs it with project name
`tgs-<deployment>-<number>` and adds four environment variables for Compose to substitute:

- `TGS_DEPLOYMENT`: deployment name
- `TGS_NUMBER`: copy number, 1 to 999
- `TGS_GPUS`: comma-separated GPU indices chosen for this copy
- `TGS_PORT`: port of this copy

`stop` supplies valid harmless values for the same variables because Compose parses the file on `down` too.
`restart: "no"` is required so that Docker never restarts a copy by itself; only the scaler starts and stops copies.

This is a complete example for a vLLM deployment named `chat-large`, served on the host network:

```yaml
services:
  vllm:
    image: vllm/vllm-openai:v0.35.0
    restart: "no"
    runtime: nvidia
    network_mode: host
    environment:
      NVIDIA_VISIBLE_DEVICES: ${TGS_GPUS}
    command:
      - --model
      - Qwen/Qwen3-32B
      - --served-model-name
      - ${TGS_DEPLOYMENT}
      - --port
      - "${TGS_PORT}"
    labels:
      tgs.deployment: ${TGS_DEPLOYMENT}
      tgs.number: ${TGS_NUMBER}
      tgs.gpus: ${TGS_GPUS}
      tgs.port: ${TGS_PORT}
```

Replace the image and model with your own. The four labels are how `list` recognises copies: a container with any of them missing is not reported as a copy.
