# Warm slices

A warm slice is a fixed part of one GPU, made with NVIDIA MIG, with its own memory and compute. Use it for a deployment
that must always answer at once but fills only a part of a GPU.

Cut a GPU, or change its slices, only while no program uses it. So first move the models that run there to other GPUs.
They keep serving:

1. In `company.yaml`, take the GPU out of `dedicated_gpus`. Run `tgs files`, and copy the changed folders.
2. Run [`tgs apply`](../controller/README.md#change-the-tier-of-a-deployment) for each deployment on it. A new copy
   starts on another GPU, then the old one stops. Without a free GPU, or a spare copy that can make room,
   nothing changes.

You do this once per GPU. A deployment that moves to a slice that exists stops nothing.

## Cut a GPU

1. Install [mig-parted](https://github.com/NVIDIA/mig-parted). On an A100, also stop monitoring programs that use the
   GPU, such as the DCGM exporter: the GPU must reset, and
   [NVIDIA's guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html) says
   that they prevent it.
2. Copy [mig-layout.example.yaml](../settings/mig-layout.example.yaml), list the GPUs and slices, then apply it:

   ```sh
   nvidia-mig-parted apply -f mig-layout.yaml -c serving
   nvidia-smi -L
   ```

3. In `company.yaml`, list the slices of the GPU in the order that `nvidia-smi -L` shows:

   ```yaml
   warm_slices: {6: [1g.10gb, 2g.20gb, 3g.40gb]}  # GPU 6
   ```

4. Run step 2 at every boot, after the NVIDIA driver loads and before Docker starts: MIG layouts do not survive a
   reboot.

## Give a deployment a slice

In its record, set `tier: warm_slice`, `slice: 2g.20gb` and `copies`. Run `tgs files`, copy the changed folders, then
run [`tgs apply`](../controller/README.md#change-the-tier-of-a-deployment). `tgs` names a slice by its GPU and its place
on it, such as `6:1`, so the name stays when a reboot gives the slice a new ID.

- One copy fits one GPU, and its weights fill at most half of the slice. The rest is for the KV cache.
- Its team says which slice is large enough for its average traffic (`average_rps`). If a slice turns out too small,
  requests wait inside the copies, and the [report](../controller/README.md#the-report) counts these minutes.
- Use a slice that you give to `tgs` for nothing else. `tgs` sees when another program uses a whole GPU, but not when
  one uses a slice.

Slices are tested in the [simulation](../simulation/README.md), where they are stand-ins. They have not run on a real
GPU yet.
