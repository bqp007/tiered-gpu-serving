# The controller

`tgs` runs on one machine without a GPU. It reads the settings, writes the files of every machine, and moves
deployments. No request passes through it: when it is down, all copies keep serving.

Its commands are `tgs check`, `tgs files`, `tgs apply`, `tgs remove`, `tgs scaler` and `tgs report`. The
[reference](https://bqp007.github.io/tiered-gpu-serving/#r-tgs) says what each one does.

## Settings

Two files: [`company.yaml`](../settings/company.example.yaml) and
[`deployments.yaml`](../settings/deployments.example.yaml). `tgs` refuses a file with an unknown field or a wrong value,
and names it. The [reference](https://bqp007.github.io/tiered-gpu-serving/#r-settings) explains each field.

The team of a deployment gives its plan with three answers:

| Question | Field | Example |
| --- | --- | --- |
| How many requests per second do you expect on average? | `average_rps` | 4 |
| How large must one copy be to handle that average? | `gpu_type` and `gpus_per_copy`, or `slice` | One A100 |
| How many times higher is your peak? | `peak_to_average` | 4 |

The last answer, rounded up, is the number of **planned copies**: here 4. They all run from the first day, while there
are GPUs for them. More run only during an update. The traffic says how many of them are **needed**. The others are
**spare**: they make room when another deployment needs their GPUs.

These fields say who sets the number of copies:

| `tier` | `copies` | What runs |
| --- | --- | --- |
| Left out | – | What its team runs today. Only the report reads the record |
| `dedicated`, `warm_slice` | Left out | The same: `tgs` starts nothing |
| `dedicated`, `warm_slice` | A number | Always so many copies |
| `dedicated`, `warm_slice` | `auto` | All planned copies, except spare ones whose GPUs another deployment needs |
| `sleep_group` | Left out, or a number for the other tiers | Only its sleeping copies |
| `sleep_group` | `auto` | Its sleeping copies. For the first days, and when it was lately too busy to share, also copies of its own, up to the planned ones |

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
it, and when Prometheus knows the server of a team by [another name](#the-report).

## Change the tier of a deployment

1. In its record, change `tier`, and set the fields that the new tier needs. `tgs check` names a missing one.
2. Run `tgs apply`. It shows the change, asks, and works step by step until what runs matches the record, here with
   `copies: 1`:

   ```
   $ docker compose -f controller/compose.yaml run --rm scaler apply chat-small
   chat-small, tier dedicated
     copies of its own now:   none
     copies of its own after: 1 on A100-80GB
     sleeps in:               small-2, small-1
   Go on? [y/N] y
     start a copy on gpu-d, device 4
     wait: the copy on gpu-d, device 4, is not ready yet
     route of chat-small: http://gpu-d.internal:9040
   chat-small: done
   ```

A scaler in `mode: act` does step 2 by itself within seconds, and does not ask.

The old copies serve until the new one is in the route, and clients keep the same address. A new model or new flags work
the same way, after `tgs files` and a copy of the changed folders. A new `image`, `model_cache` or
`start_timeout_minutes` in `company.yaml` is part of every compose file, so it replaces the copies of all deployments.

| What happens | What is true then |
| --- | --- |
| No free device for the new copy | A spare copy of another deployment makes room, once its answers are complete |
| No spare copy either, or no metrics that show one | `no room`. Nothing changed. The message names the machines that do not answer |
| A router does not answer, or the files on a machine are older than the settings | Nothing changed. The message names the machine |
| A GPU machine does not answer | The new copy starts on another one. A copy on the lost machine counts as failed after three minutes. If Traefik still reaches it, it keeps serving, and the command waits for the machine |
| The new copy does not get ready | It is stopped, its last log lines are shown, and the old copies serve |
| No sleeping copy can answer yet | The command waits, and the last copy of its own keeps serving |
| A step has no effect for a minute, or nothing changes for longer than a copy may take to start | The command ends and names what it waited for |
| The command ends early | Every copy in the route still serves. Run it again: it goes on from what runs |

`tgs apply` follows the same rules as the scaler, and reads the traffic as it does. So with `copies: auto`, a
deployment that moves to a sleep group keeps GPUs of its own while it is new, and until it was quiet enough to share for
30 minutes. With a number in `copies`, it gives back all of them at once.

A deployment that leaves a sleep group keeps its sleeping copies there. They answer when its other copies are full or
lost, and a change back takes seconds. They hold system RAM. To remove them, keep this order, so that no route leads to
something that is gone:

1. Delete `sleep_groups` from the record, and run `tgs files`.
2. Copy the folders of the routers, without deleting old files there.
3. Run `tgs apply <deployment>`: its route no longer needs the sleeping copies.
4. Copy all folders, and delete old files.

## Remove a deployment

Only the operators can do this. First, its clients stop calling it. Then:

1. Delete its record.
2. Run `tgs remove <name>`, in the same container as `tgs apply`. It takes away the route, waits for the answers in
   progress for at most `max_restart_limit_s`, and stops the copies with a GPU or a slice of their own.
3. Run `tgs files` and [copy the folders](../docs/install.md#prepare-a-gpu-machine), the routers first. This deletes its
   key and its sleeping copies.

If a machine does not answer, the command names it. Run the command again when the machine is back.

## The scaler

Every ten seconds, the scaler reads the load from Prometheus and the state of the machines. Then it corrects the
routes, and starts or stops copies, at most four a minute (`scaler.actions_per_minute`). It moves only deployments
with `copies` in their record, and only on the devices in `dedicated_gpus` and `warm_slices`.

| When | What it does with `copies: auto` |
| --- | --- |
| A GPU is free | Starts a planned copy that does not run, needed or spare. For the loss of a machine, it keeps room: free GPUs, or those of spare copies |
| The load is above 70%, or requests wait long inside the copies | Counts more of the planned copies as needed |
| No GPU is free for a needed copy, or only one that it keeps for the loss of a machine | Takes spare copies out of the route, as few as possible and those of the least important deployment first. Stops them once their answers are complete, and then starts the needed one |
| For 30 minutes, fewer copies would have been enough with at most 60% load | Counts only these as needed. The number never goes below a floor that it computes from the past traffic |
| The deployment is new: less than 7 days of traffic are known (`placement.history_days`, from 1 day) | Counts all planned copies as needed |
| The tier is `sleep_group`, and for 30 minutes the deployment was quiet enough to share a GPU | Stops all copies with devices of their own. The sleeping copies answer |

It changes only the number of copies, never their size. The
[reference](https://bqp007.github.io/tiered-gpu-serving/#r-scaling) has the exact rules, and who gets a free GPU first.

### See what it would have done

```sh
tgs scaler replay    # the last 7 days; --days changes it
```

The replay runs your own past traffic through the rules. It prints, per deployment, the copies held today and those
that the traffic needs, and the minutes over capacity. It leaves out the first days, in which all planned copies are
needed, and past waiting, because that depends on the copies of that time. A new copy serves after `copy_start_s` of its
record, 180 when left out. The replay takes all GPUs that you give to `tgs` as free, so subtract those of deployments
with a fixed number of copies.

### Go live

Set `copies: auto` in a record, and start the scaler with `mode: dry_run`. It logs each action and takes none. When the
log looks right, set `mode: act`. Copies that were started by hand keep serving until the scaler's copies are ready.

```sh
docker compose -f controller/compose.yaml up -d && docker compose -f controller/compose.yaml logs -f
```

Settings take effect within ten seconds, without a restart. **`mode: pause` is the kill switch**: the scaler stops
acting, and all copies keep serving. Run one scaler only.

### When something fails

| What fails | What the scaler does |
| --- | --- |
| A copy's container ends | Replaces it within seconds. Traefik stops sending to it within seconds |
| A copy stops answering | The same, after three minutes |
| A machine is down | Logs why it does not answer. After three minutes, takes its copies out of the route and starts the lost floors on the other machines, highest priority first. A copy that Traefik still reaches stays in the route |
| A copy does not start on a GPU | Tries another GPU, if need be that of a spare copy, and takes that one last for an hour. The log has the last lines of the copy |
| No free GPU, and no spare copy | Logs `no room` every ten seconds with the deployment and the missing copies |
| Prometheus is down, or has a gap | Counts every copy that runs as needed, so none makes room. Still replaces failed copies |
| One Traefik instance is down | Goes on with the other; the first gets the routes when it is back. Until then, copies that left the route keep running, because the first may still send to them |
| No GPU machine or no Traefik answers, or a settings file is wrong | Does nothing, and logs why |
| The scaler restarts | Goes on from what runs, and computes the floors again. Until Prometheus answers, every deployment keeps the copies it has: at least one, or two when no outage is accepted |

## The report

```sh
tgs report             # writes out/report/report.md, from the last 7 days (placement.history_days)
tgs report --days 1    # from the last day: shows a change early, but a weekend looks idle
```

Run it as often as you want to act on it. Once a day, for example with cron, is a good start.

| Section | What it shows |
| --- | --- |
| GPUs | Utilization and memory of each GPU, and how many were at 0% in every sample |
| GPUs by team | For each team, the GPUs that its deployments hold and how many of them its traffic leaves unused. It names the deployments that use less than 10% of theirs, and those of them that may share. The team with the most unused GPUs comes first |
| The plan and the traffic | For each deployment, the days measured, the planned and the measured average and peak, the copies planned and held, and the minutes in which its copies were full |
| Suggested moves | A tier for each deployment with the reason, and the GPU memory that the move would free. A missing field of the record is named. Then the whole GPUs that all moves together would free |
| Sleep groups | The minutes in which the active members did not fit awake together, also with one other machine lost |

What is not measured, or not in the record, shows as `unknown`. A sum with such a part says `at least`.

It only reads Prometheus, and no other part needs it.

The report finds a server by its label `model_name`. For a copy that `tgs` starts, that is the `name` of the record. A
server that its team starts often has another one, such as `Qwen/Qwen3-4B`: put it into the record as `prometheus_name`.
Remove that line when `tgs` starts the copies. The history stays under the old name, so the deployment counts as new.

Two teams may serve a model under the same name. As long as only the report reads your records, tell such servers apart
by another label, such as `instance`: name it in `prometheus.deployment_label`, use it in the first four
`prometheus.queries` in place of `model_name`, and write one record per server with `prometheus_name: 10.0.0.7:8000`.

## The code

In `tgs/`, `cli.py` is the command, `settings.py` reads and checks your two files, and `fleet.py` describes what runs
and the steps that change it. The rest is in three folders:

| Folder | What it does | Modules |
| --- | --- | --- |
| `commands/` | One module for each command that you run | `files`, `check`, `apply`, `remove`, `report`, `scaler`, and `replay` for `tgs scaler replay` |
| `decisions/` | The rules. They open no file and no connection, so a test needs no machine | `traffic`: how busy a deployment is. `tiers`: which tier fits. `copies`: how many copies. `placement`: on which GPUs. `roles`: what each copy does now. `decide`: the next steps |
| `connections/` | What goes to and comes from other programs | `observer`: the GPU machines and routers. `health`: when a copy counts as ready or failed. `routes`: Traefik's files, and what its API answers. `prometheus`: the metrics. `demand`: how many copies each deployment needs by them, for the scaler, `tgs apply` and `tgs check` |

To change a rule, start in `decisions/`. `tgs-machine`, beside `tgs/`, is a program of its own: it runs on the GPU
machines and the router machines.
