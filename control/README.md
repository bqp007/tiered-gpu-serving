# Control

`tgs` runs on one machine without a GPU. It reads the settings, writes the files of every machine, and moves
deployments. No request passes through it: when it is down, all copies keep serving.

| Command | What it does |
| --- | --- |
| `tgs check` | Reads the settings and stops at the first error. With `--connections`, it also tries the connections and compares what runs with the records |
| `tgs files` | Writes one folder for each machine to `out/machines/`. [You copy them](../machines/README.md) |
| `tgs apply <deployment>` | Makes what runs match the record: another tier, other flags, another model |
| `tgs scaler run` | Does the same for all records each minute, and follows the traffic |
| `tgs scaler replay` | Shows what the scaler would have done with your past traffic |
| `tgs report` | Measures each deployment and suggests a tier. It changes nothing |

## Settings

| File | Content |
| --- | --- |
| [`company.yaml`](../config/company.example.yaml) | Machines, GPU types, sleep groups, routers, Prometheus and its queries, the scaler's rules |
| [`deployments.yaml`](../config/deployments.example.yaml) | One record per deployment |

`tgs` refuses a file with an unknown field or a wrong value, and names it.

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

`tgs apply`, the scaler and `tgs check --connections` need [`tgs-machine`](../machines/README.md#let-tgs-start-copies) on
the machines and an SSH key. As root, create the key, and record the machines' host keys. Compare them with the real
ones: `tgs` refuses a machine whose key it does not know.

```sh
install -d -m 700 control/ssh
ssh-keygen -t ed25519 -N '' -C tgs -f control/ssh/id_ed25519
ssh-keyscan gpu-a.internal gpu-b.internal gpu-c.internal gpu-d.internal \
    router-1.internal router-2.internal > control/ssh/known_hosts
docker compose -f control/compose.yaml run --build --rm scaler check --connections
```

Run `tgs apply` in the same way, because the key is in this container only.

The check prints one line per connection and names what is missing. The lines about Prometheus may say `FAILED` for a good
reason: a deployment that does not run yet has no metrics, and the GPU queries need NVIDIA's DCGM exporter, which only
the report uses. A deployment also shows `FAILED` during the minutes in which the scaler starts or stops a copy of it.

## Change the tier of a deployment

1. In its record, change `tier`, and set the fields that the new tier needs. `tgs check` names a missing one.
2. Run `tgs apply`. It shows the change, asks, and works step by step until what runs matches the record:

   ```
   $ docker compose -f control/compose.yaml run --rm scaler apply chat-small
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

The old copies serve until the new one is in the route, and clients keep the same address. A new model or new flags work
the same way, after `tgs files` and a copy of the changed folders.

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

| Rule | Value |
| --- | --- |
| Add copies when the load is above 70% of what the running copies can serve | `scaler.add_at_load` |
| Remove one copy when the load stays under 30% for 30 minutes. This share is at most half of the one above | `scaler.remove_below_load`, `remove_after_minutes` |
| Never go below the floor. The scaler computes it from the last 14 days, each week and when the record or this rule changes: at least one copy, two on different machines when no outage is accepted, enough for the lowest hour, and enough spare capacity for the fastest rise during one copy start | `placement.history_days` |
| Never go above the ceiling: the copies for the forecast peak | `forecast_peak_rps` in the record |
| Lend one GPU to a deployment of a sleep group that had requests in progress for more than half of the last 30 minutes, if one is free beyond the headroom (the next row). Take it back when the metrics show that this has ended | `copies: auto` in the record, `placement.idle_share` |
| Headroom: keep GPUs free so that the floors survive the failure of any one machine | `scaler.headroom_scope` |
| Give free GPUs in priority order; never stop a running copy for another deployment | `priority` in the record |
| Pass requests above the limit of the copies to a sleeping copy, or refuse them with 429 when there is none | `capacity.concurrent` in the record |
| Replace copies of an old version one at a time. During that time, the deployment has one copy more, or two when no outage is accepted | The record, and its compose file |

A copy leaves the route first, finishes its requests, and is stopped then.

### See what it would have done

```sh
tgs scaler replay --days 7
```

The replay runs your own past traffic through the rules. It prints, per deployment, the copies held today (`placed_on`
in its record) and with the scaler, and the minutes over capacity. Traffic that jumps within one copy start gets a high
floor, so the scaler saves little for it. The replay takes all GPUs that you give to `tgs` as free, so subtract those of
deployments with a fixed number of copies.

### Go live

Set `copies: auto` in a record, and start the scaler with `mode: dry_run`. It logs each action and takes none. When the
log looks right, set `mode: act`. Copies that were started by hand keep serving until the scaler's copies are ready.

```sh
docker compose -f control/compose.yaml up -d && docker compose -f control/compose.yaml logs -f
```

Settings take effect in the next minute, without a restart. **`mode: pause` is the kill switch**: the scaler stops
acting, and all copies keep serving. Run one scaler only.

### When something fails

| What fails | What the scaler does |
| --- | --- |
| A copy's container ends | Replaces it in the next minute. Traefik stops sending to it within seconds |
| A copy stops answering | The same, after three minutes |
| A machine is down | After three minutes, takes its copies out of the route and starts the lost floors on the other machines, highest priority first. A copy that Traefik still reaches stays in the route |
| A copy does not start on a GPU | Tries another GPU, and takes that one last for an hour. The log has the last lines of the copy |
| No free GPU | Logs `no room` each minute with the deployment and the missing copies |
| Prometheus is down, or has a gap | Removes no copy for low traffic and takes back no lent GPU, keeps the floors, still replaces failed copies |
| One Traefik instance is down | Goes on with the other; the first gets the routes when it is back. Until then, copies that left the route keep running, because the first may still send to them |
| No GPU machine or no Traefik answers, or a settings file is wrong | Does nothing, and logs why |
| The scaler restarts | Goes on from what runs, and computes the floors again. Until Prometheus answers, a floor is one copy, or two when no outage is accepted |

## The weekly report

```sh
tgs report    # writes out/report/report.md
```

The report shows the utilization of each GPU, the suggested tier of each deployment with the reason, and the GPU memory
that the move would free. A deployment whose record lacks a field is listed with the missing field. For each sleep
group, it counts the minutes in which the active members did not fit awake together, also with one other machine lost.
It only reads Prometheus, and no other part needs it.
