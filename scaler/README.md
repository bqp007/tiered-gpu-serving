# Scaler

The scaler starts and stops copies of a deployment so that their number follows the traffic. Once a minute it reads the
load from Prometheus and the state of the fleet from the machines, then takes at most four actions. It acts only on the
deployments in `scaler.deployments` and on the GPUs in each machine's `scaler_gpus`. No request passes through it: when
it is down, all copies keep serving.

## Its rules

| Rule | Value in `company.yaml` |
| --- | --- |
| Add copies when the load reaches 70% of what the running copies can serve | `add_at_load` |
| Remove one copy when the load stays under 30% for 30 minutes. This value is at most half of the one above | `remove_below_load`, `remove_after_minutes` |
| Never go below the floor. The scaler computes it each week from the last 14 days: at least one copy, two on different machines when no outage is accepted, enough for the lowest hour, and enough spare capacity for the fastest rise during one copy start | `placement.history_days` |
| Never go above the ceiling: the copies for the team's forecast peak | `forecast_peak_rps` in the record |
| Keep GPUs free so that the floors survive the failure of any one machine | `headroom_scope` |
| Give free GPUs in priority order; never stop a running copy for another deployment | `priority` in the record |
| Answer requests above the copies' limit with HTTP 429 | `capacity.concurrent` in the record |
| Replace copies of an old version one at a time. The new copy may borrow a GPU that is kept free. While the deployment has fewer copies than its load needs, the update waits, and the log says so | The deployment's compose file |

A copy leaves the copy list first, finishes its requests, and is stopped then.

## See what it would have done

```sh
tgs scaler replay --days 7
```

The replay runs your own past traffic through the rules. It prints, per deployment, the copies held today and with the
scaler, and the minutes over capacity. Traffic that jumps within one copy start gets a high floor, so the scaler saves
little for it.

## Go live

1. Set up the [router](../router/README.md), and [tgs-machine](../machine-helper/README.md) on the GPU and router
   machines.
2. As root, create the scaler's SSH key in `scaler/ssh`. Record the machines' host keys there too, and compare them
   with the real ones: the scaler refuses a machine whose key it does not know.

   ```sh
   install -d -m 700 scaler/ssh
   ssh-keygen -t ed25519 -N '' -C tgs-scaler -f scaler/ssh/id_ed25519
   ssh-keyscan gpu-a.internal gpu-b.internal router-1.internal router-2.internal > scaler/ssh/known_hosts
   ```

3. Fill in the scaler's fields in the deployment's record and add the deployment to `scaler.deployments`.
4. Check every connection. This prints one line per connection and names what is missing:

   ```sh
   docker compose -f scaler/compose.yaml run --build --rm scaler check --connections
   ```

   Two lines may say `FAILED` for a good reason: a deployment that does not run yet has no metrics, and the GPU queries
   need NVIDIA's DCGM exporter, which only the weekly report uses.

5. Start it with `mode: dry_run`. It logs each action and takes none. When the log looks right, set `mode: act`. Copies
   that were started by hand keep serving until the scaler's copies are ready.

   ```sh
   docker compose -f scaler/compose.yaml up -d && docker compose -f scaler/compose.yaml logs -f
   ```

Settings take effect in the next minute, without a restart. **`mode: pause` is the kill switch**: the scaler stops
acting, and all copies keep serving. Run one scaler only.

## When something fails

| What fails | What the scaler does |
| --- | --- |
| A copy ends or stops answering | Replaces it. Traefik stops sending to it within seconds |
| A machine is down | After three failed checks, takes its copies out of the copy list and starts the lost floors on the other machines, highest priority first. A copy that Traefik still reaches stays in the list |
| A copy does not start on a GPU | Tries another GPU, and avoids that one for an hour |
| No free GPU | Logs `no room` each minute with the deployment and the missing copies |
| Prometheus is down | Stops no copy, keeps the floors, still replaces failed copies |
| One Traefik instance is down | Goes on with the other; the first gets the copy lists when it is back |
| No GPU machine or no Traefik answers, or a settings file is wrong | Does nothing, and logs why |
| The scaler restarts | Goes on from what runs. It keeps no state that it needs |

Each action and its reason go to the container's log and to `actions.jsonl` in its volume.
