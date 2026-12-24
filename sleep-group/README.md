# Sleep groups

A sleep group is several vLLM deployments that share one GPU. The busy ones are awake; the others sleep, with their
weights in system RAM. A request for a sleeping member waits while it wakes. llama-swap decides who sleeps: a member
with requests in progress never does, and the awake members' memory caps always fit the GPU.

## Set up a group

1. Build the image. It is the vLLM image plus llama-swap and [member](member.go), a small program that wakes, starts and
   stops one vLLM server:

   ```sh
   docker build -t sleep-group:v1 sleep-group
   ```

2. Describe the group in `config/groups.yaml`: its GPU, its members and each member's memory cap. A cap covers the
   weights and the KV cache that the member needs. Then write its files:

   ```sh
   tgs sleep-group small-models
   ```

   The command refuses a group that does not fit. It counts, for each member, 2 GB of GPU memory while it sleeps, and
   10 GB of system RAM on top of its weights. Both come from the [benchmark](../benchmarks/README.md) and are settings
   in `company.yaml` (`placement.sleeping_memory_gb`, `placement.server_ram_gb`). The seven measured models kept 0.8 to
   4.0 GB, 1.8 GB on average. Raise the first value to 4 when most members have a hybrid architecture, as Qwen3.5 and
   Qwen3.6 do.

3. Copy `out/sleep-groups/small-models/machine/` to the GPU machine and start it:

   ```sh
   echo 'MODEL_CACHE=/srv/hf-cache' > .env
   docker compose up -d
   docker compose logs -f    # "warm-up <member>: ready after ... s", one member after the other
   ```

4. Copy `out/sleep-groups/small-models/router/*.yaml` to `/etc/traefik/routes` on both
   [router machines](../router/README.md).

**To change the group, edit `groups.yaml`, run `tgs sleep-group` again, copy the files again and run
`docker compose up -d`.** The running group takes over a new list of members without a restart: requests in progress
get 30 s to end, new and changed members warm up, and all keys stay. Only a new GPU, port or image restarts the
container. Do it at a quiet time, because a request that waits for a wake at that moment gets an error. When a
deployment ends for good, delete its file from `/etc/traefik/routes` on both router machines too.

| What | How |
| --- | --- |
| Models that are private or need a licence | Put `HF_TOKEN` in `.env`, beside `MODEL_CACHE` |
| Clients that must show a key | List the member in `clients_send_key`. Its key is in `auth.yaml` |
| Metrics | Prometheus scrapes `metrics_port`: one page with the vLLM metrics of all members |
| Firewall | Docker opens published ports past the machine's own rules. Limit `port` to the routers and `metrics_port` to Prometheus in Docker's `DOCKER-USER` chain |
| Secrets | `auth.yaml`, `warm-up.json` and the router files hold keys and are readable by their owner only |

## How a request wakes a member

![llama-swap decides who may be awake. For a sleeping member it first puts others to sleep, then starts `member serve`, which wakes vLLM and opens the member's port only when vLLM is awake.](../docs/sleep-group.svg)

llama-swap can only start and stop programs. `member` makes a sleeping vLLM look like one:

| llama-swap | `member` | When it goes wrong |
| --- | --- | --- |
| starts a model | `member serve` wakes the member's vLLM, or starts it the first time. It opens the port when vLLM is awake, then passes all bytes on | A wake that fails or takes more than 30 s: vLLM is stopped, and the next request starts it again |
| stops a model | `member sleep` waits for the last requests, then puts vLLM to sleep | A sleep that takes more than 30 s: vLLM is stopped, so that its GPU memory is free |
| sees that a model ended | `member serve` ends when its vLLM ends | The next request starts it again |
