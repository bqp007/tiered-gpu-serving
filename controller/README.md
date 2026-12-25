# The controller

`tgs` runs on one machine without a GPU. It reads the settings, writes the files of every machine, and moves
deployments. No request passes through it: when it is down, all copies keep serving.

Its commands are `tgs check`, `tgs files`, `tgs apply`, `tgs scaler` and `tgs report`. The
[reference](https://bqp007.github.io/tiered-gpu-serving/#r-tgs) says what each one does.

## Settings

Two files: [`company.yaml`](../settings/company.example.yaml) and
[`deployments.yaml`](../settings/deployments.example.yaml). `tgs` refuses a file with an unknown field or a wrong value,
and names it. The [reference](https://bqp007.github.io/tiered-gpu-serving/#r-settings) explains each field.

These fields say who sets the number of copies:

| `tier` | `copies` | What runs |
| --- | --- | --- |
| Left out | – | What its team runs today. Only the report reads the record |
| `dedicated`, `warm_slice` | Left out | The same: `tgs` starts nothing |
| `dedicated`, `warm_slice` | A number | Always so many copies |
| `dedicated`, `warm_slice` | `auto` | As many as the traffic needs, up to the forecast peak |
| `sleep_group` | Left out, or a number for the other tiers | Only its sleeping copies |
| `sleep_group` | `auto` | Its sleeping copies. While it is too busy to share, also one dedicated copy |

Set `copies` for each deployment that may change its tier, and `slice` if it may move to a warm slice. `tgs apply` needs
`copies`, and `tgs files` then prepares the machines for these tiers.

## Reach the machines

`tgs apply`, the scaler and `tgs check --connections` need [`tgs-machine`](../docs/install.md#let-tgs-start-copies) on
the machines and an SSH key. As root, create the key, and record the machines' host keys. Compare them with the real
ones: `tgs` refuses a machine whose key it does not know.

```sh
install -d -m 700 controller/ssh
ssh-keygen -t ed25519 -N '' -C tgs -f controller/ssh/id_ed25519
ssh-keyscan gpu-a.internal gpu-b.internal gpu-c.internal gpu-d.internal \
    router-1.internal router-2.internal > controller/ssh/known_hosts
docker compose -f controller/compose.yaml run --build --rm scaler check --connections
```

Run `tgs apply` in the same way, because the key is in this container only.

The check prints one line per connection and names what is missing. The lines about Prometheus may say `FAILED` for a
good reason: a deployment that does not run yet has no metrics, and the GPU queries need NVIDIA's DCGM exporter, which
only the report uses. A deployment also shows `FAILED` during the minutes in which the scaler starts or stops a copy of
it.

## Change the tier of a deployment

1. In its record, change `tier`, and set the fields that the new tier needs. `tgs check` names a missing one.
2. Run `tgs apply`. It shows the change, asks, and works step by step until what runs matches the record:

   ```
   $ docker compose -f controller/compose.yaml run --rm scaler apply chat-small
   chat-small, tier dedicated
     copies of its own now:   none
     copies of its own after: 1 on A100-80GB
     sleeps in:               small-2, small-1
   Go on? [y/N] y
     start a copy on gpu-d, device 4
     wait: the copy on gpu-d, device 4, is not ready yet
     route: http://gpu-d.internal:9040
   chat-small: done
   ```

A scaler in `mode: act` does step 2 by itself within a minute, and does not ask.

The old copies serve until the new one is in the route, and clients keep the same address. A new model or new flags work
the same way, after `tgs files` and a copy of the changed folders. A new `image`, `model_cache` or
`start_timeout_minutes` in `company.yaml` is part of every compose file, so it replaces the copies of all deployments.

| What happens | What is true then |
| --- | --- |
| No free device for the new copy | `no room`. Nothing changed. The message names the machines that do not answer |
| A router does not answer, or the files on a machine are older than the settings | Nothing changed. The message names the machine |
| A GPU machine does not answer | The new copy starts on another one. A copy on the lost machine counts as failed after three minutes. If Traefik still reaches it, it keeps serving, and the command waits for the machine |
| The new copy does not get ready | It is stopped, its last log lines are shown, and the old copies serve |
| No sleeping copy can answer yet | The command waits, and the last copy of its own keeps serving |
| A step has no effect for a minute, or nothing changes for longer than a copy may take to start | The command ends and names what it waited for |
| The command ends early | Every copy in the route still serves. Run it again: it goes on from what runs |

With `copies: auto`, only the scaler changes the number of copies between the limits. So a deployment that moves to a
sleep group keeps one GPU of its own, until the scaler knows that it is quiet enough to share. With a number in
`copies`, it gives back all of them at once.

A deployment that leaves a sleep group keeps its sleeping copies there. They answer when its other copies are full or
lost, and a change back takes seconds. They hold system RAM. To remove them, keep this order, so that no route leads to
something that is gone:

1. Delete `sleep_groups` from the record, and run `tgs files`.
2. Copy the folders of the routers, without deleting old files there.
3. Run `tgs apply <deployment>`: its route no longer needs the sleeping copies.
4. Copy all folders, and delete old files.

To retire a deployment, delete its record, run `tgs files` and copy the folders. Then delete
`routes/<name>.copies.yaml` on the routers, and remove its containers, which have the label `tgs.deployment=<name>`.

## The scaler

Once a minute, the scaler reads the load from Prometheus and the state of the machines. Then it corrects the routes, and
starts or stops at most four copies (`scaler.actions_per_minute`). It moves only deployments with `copies` in their
record, and only on the devices in `dedicated_gpus` and `warm_slices`.

It keeps the number of copies between a floor, which it computes from the past traffic, and a ceiling, the forecast
peak. The [reference](https://bqp007.github.io/tiered-gpu-serving/#r-scaling) has the rules: when it adds, removes and
lends copies, and who gets a free GPU first.

### See what it would have done

```sh
tgs scaler replay    # the last 14 days; --days changes it
```

The replay runs your own past traffic through the rules. It prints, per deployment, the copies held today (`placed_on`
in its record) and with the scaler, and the minutes over capacity. Traffic that jumps within one copy start gets a high
floor, so the scaler saves little for it. The replay takes all GPUs that you give to `tgs` as free, so subtract those of
deployments with a fixed number of copies.

### Go live

Set `copies: auto` in a record, and start the scaler with `mode: dry_run`. It logs each action and takes none. When the
log looks right, set `mode: act`. Copies that were started by hand keep serving until the scaler's copies are ready.

```sh
docker compose -f controller/compose.yaml up -d && docker compose -f controller/compose.yaml logs -f
```

Settings take effect in the next minute, without a restart. **`mode: pause` is the kill switch**: the scaler stops
acting, and all copies keep serving. Run one scaler only.

### When something fails

| What fails | What the scaler does |
| --- | --- |
| A copy's container ends | Replaces it in the next minute. Traefik stops sending to it within seconds |
| A copy stops answering | The same, after three minutes |
| A machine is down | Logs why it does not answer. After three minutes, takes its copies out of the route and starts the lost floors on the other machines, highest priority first. A copy that Traefik still reaches stays in the route |
| A copy does not start on a GPU | Tries another GPU, and takes that one last for an hour. The log has the last lines of the copy |
| No free GPU | Logs `no room` each minute with the deployment and the missing copies |
| Prometheus is down, or has a gap | Removes no copy for low traffic and takes back no lent GPU, keeps the floors, still replaces failed copies |
| One Traefik instance is down | Goes on with the other; the first gets the routes when it is back. Until then, copies that left the route keep running, because the first may still send to them |
| No GPU machine or no Traefik answers, or a settings file is wrong | Does nothing, and logs why |
| The scaler restarts | Goes on from what runs, and computes the floors again. Until Prometheus answers, a floor is one copy, or two when no outage is accepted |

## The report

```sh
tgs report             # writes out/report/report.md, from the last 14 days (placement.history_days)
tgs report --days 1    # from the last day: shows a change early, but a weekend looks idle
```

Run it as often as you want to act on it. Once a day, for example with cron, is a good start.

The report shows the utilization of each GPU, the suggested tier of each deployment with the reason, and the GPU memory
that the move would free. A deployment whose record lacks a field is listed with the missing field. For each sleep
group, it counts the minutes in which the active members did not fit awake together, also with one other machine lost.
It only reads Prometheus, and no other part needs it.

## The code

In `tgs/`, `cli.py` is the command, `settings.py` reads and checks your two files, and `fleet.py` describes what runs
and the steps that change it. The rest is in three folders:

| Folder | What it does | Modules |
| --- | --- | --- |
| `commands/` | One module for each command that you run | `files`, `check`, `apply`, `report`, `scaler`, and `replay` for `tgs scaler replay` |
| `decisions/` | The rules. They open no file and no connection, so a test needs no machine | `traffic`: how busy a deployment is. `tiers`: which tier fits. `copies`: how many copies. `placement`: on which GPUs. `decide`: the next steps |
| `connections/` | What goes to and comes from other programs | `observer`: the GPU machines and routers. `health`: when a copy counts as ready or failed. `routes`: Traefik's files, and what its API answers. `prometheus`: the metrics |

To change a rule, start in `decisions/`. `tgs-machine`, beside `tgs/`, is a program of its own: it runs on the GPU
machines and the router machines.
