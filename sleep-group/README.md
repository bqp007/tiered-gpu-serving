# Sleep groups

A sleep group is several vLLM deployments that share one GPU. The busy ones are awake; the others sleep, with their
weights in system RAM. A request for a sleeping member waits while it wakes. llama-swap decides who sleeps: a member
with requests in progress never does, and the awake members' memory caps always fit the GPU.

## Set up a group

1. Build the image. It is the vLLM image plus llama-swap and a patched `vllm-wrapper`:

   ```sh
   docker build -t sleep-group:v1 sleep-group
   ```

2. Describe the group in `config/groups.yaml`: its GPU, its members and each member's memory cap. A cap covers the
   weights and the KV cache that the member needs. Then write its files:

   ```sh
   tgs sleep-group small-models
   ```

   The command refuses a group whose members cannot fit the GPU or the RAM.

3. Copy `out/sleep-groups/small-models/machine/` to the GPU machine and start it:

   ```sh
   MODEL_CACHE=/srv/hf-cache docker compose up -d
   docker compose logs -f    # "warm-up <member>: ready after ... s", one member after the other
   ```

4. Copy `out/sleep-groups/small-models/router/*.yaml` to `/etc/traefik/routes` on both
   [router machines](../router/README.md).

To add a member, edit `groups.yaml`, run `tgs sleep-group` again and restart the group. The members already there keep
their keys. All members of the group are down until they have started again.

`auth.yaml`, `warm-up.json` and the router files hold keys: they are written readable by their owner only.

Docker opens the group's port past the machine's own firewall rules. To limit it to the router machines, add the rule
to Docker's `DOCKER-USER` chain.

## The patch

`vllm-wrapper.patch` closes four gaps in the wrapper of llama-swap v286:

| Gap | With the patch |
| --- | --- |
| A failed wake is only logged, and requests then reach a sleeping server | The wrapper opens only after `/is_sleeping` reports awake. When the wake fails or passes `--sleep-timeout`, it stops vLLM, so that no GPU memory stays held |
| When vLLM dies, the wrapper stays up and returns errors | The wrapper ends, and llama-swap starts the member on its next request |
| A sleep call that hangs keeps the GPU memory | Past `--sleep-timeout`, the wrapper stops vLLM |
| llama-swap waits 10 s after each sleep, because the sleeping vLLM holds the wrapper's output open | With `--log-file`, vLLM has its own output |

## Tested

- With the real llama-swap, the patched wrapper and a program that stands in for vLLM: members take turns within the
  memory limit, a busy member is never put to sleep, and a killed server, a failed wake and a hung sleep each recover.
  A wake that first puts another member to sleep added 0.3 s; before the patch, 10.3 s.
- Not yet on a GPU: the image, real wake times, and several vLLM servers starting on one GPU.
