# Warm slices

A warm slice is a fixed part of one GPU, made with NVIDIA MIG, with its own memory and compute. Use it for a
deployment that must always answer at once but fills only a part of a GPU. Its copies are set by hand; the scaler
does not touch them.

Changing a GPU's MIG layout stops everything that runs on it. Move its copies away first.

## Set up a machine

1. Install [mig-parted](https://github.com/NVIDIA/mig-parted).
2. Copy `mig-layout.example.yaml`, list the GPUs and slices, then apply it:

   ```sh
   nvidia-mig-parted apply -f mig-layout.yaml -c serving
   ```

3. Write the IDs of the slices to a file. A variable keeps its name when the ID behind it changes:

   ```sh
   ./slice-env > slices.env    # SLICE_3_2G_20GB_0=MIG-...
   ```

4. Give a deployment its slice in its compose file, then start it:

   ```yaml
   services:
     vllm:
       image: vllm/vllm-openai:v0.35.0
       restart: unless-stopped
       runtime: nvidia
       ports: ["9100:8000"]
       environment:
         NVIDIA_VISIBLE_DEVICES: ${SLICE_3_2G_20GB_0}
       command: [--model, Qwen/Qwen3-4B, --served-model-name, chat-small]
   ```

   ```sh
   docker compose --env-file slices.env up -d
   ```

5. Give clients its address, `http://<machine>:9100`, or write its [copy list](../router/README.md) by hand.
6. Run steps 2 to 4 at every boot, after the NVIDIA driver loads: MIG layouts do not survive a reboot, and the new
   slices have new IDs.

## Admit a deployment

- One copy fits one GPU, and its weights fill at most half of the slice. The rest is for the KV cache.
- Load-test one copy on the slice, at the deployment's context length and concurrency. Admit it when it meets its
  latency target.

This folder has not run on a GPU yet. `slice-env` is tested on sample output of `nvidia-smi -L`.
