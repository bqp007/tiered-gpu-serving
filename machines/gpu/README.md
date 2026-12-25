# tgs-gpu

`tgs-gpu` stands in front of the vLLM servers of one GPU. It is about 1,000 lines of Go without dependencies, in one image
with vLLM. `tgs files` writes its settings and its compose file.

| The GPU has | What `tgs-gpu` does |
| --- | --- |
| One model: a dedicated copy or a warm slice | Watches the server, and starts it again when it ends or freezes |
| Several models, its members: a sleep group | The same. The members in use are awake; the others sleep, with their weights in system RAM, and wake for their next request |

**Its promise for a sleep group: a request reaches an awake member within the wait limit, or gets an error that says
what to do.** The limit is `accepted_wait_s` in the deployment's record, 10 s when left out.

## Set up two sleep groups

Two groups on two machines hold each other's second copies: when one is lost, the other one answers.

1. Give each group a GPU in `company.yaml` (`sleep_groups`). In the record of each member, set `tier: sleep_group`,
   `sleep_groups: [<main copy>, <second copy>]` and `awake_memory_gb`, the GPU memory for its weights and its KV cache.
   `tgs check` names a field that is missing.
2. [Prepare both GPU machines](../README.md#prepare-a-gpu-machine), and copy the folders that `tgs files` wrote. Then, on
   each of them:

   ```sh
   docker compose -f /etc/tiered-gpu-serving/sleep-groups/<group>/compose.yaml up -d
   docker compose -f /etc/tiered-gpu-serving/sleep-groups/<group>/compose.yaml logs -f
   ```

   A member is ready when the log says `<member>: asleep after ... s`.
3. Copy the folders of the two [routers](../router/README.md).

`tgs` refuses a group that does not fit. For each member, it sets aside 2 GB of GPU memory, which a vLLM server keeps
while it sleeps, and 10 GB of system RAM on top of the weights. Both are settings (`placement.sleeping_memory_gb`,
`placement.server_ram_gb`). The seven measured models kept 0.8 to 4.0 GB, 1.8 GB on average. Raise the first value to 4
when most members have a hybrid architecture, as Qwen3.5 and Qwen3.6 do.

| What | How |
| --- | --- |
| Names that clients send as `model` today | They keep working: the names in the record's `--served-model-name`, or else the model's own name |
| Clients that must show a key | Add vLLM's `--api-key` to `serving_flags` |
| Firewall | Docker opens published ports past the machine's own rules. Limit them to the routers, Prometheus and the control machine in Docker's `DOCKER-USER` chain |
| Secrets | `keys.json`, the settings of a sleep group and its routes hold keys. All files that `tgs files` writes are readable by their owner only |

## Change a sleep group

Edit the records, run `tgs files`, and copy the folders. A running group applies its new settings within 2 seconds. No
other member is restarted, and all keys stay.

| Change | What to do |
| --- | --- |
| A deployment joins | Copy the folder of one machine and wait for `asleep after` in its log. Then the other machine, then the routers |
| A deployment leaves for another tier | [Change its tier](../../control/README.md#change-the-tier-of-a-deployment). The group keeps its sleeping copy as a backup, until you remove `sleep_groups` from the record |
| Other flags or another model | Copy the folder of one machine after the other. Requests in progress get 30 s to end, then the new server loads. The second copy answers meanwhile |
| Another image or port | The same, and `docker compose up -d` on one machine after the other |
| The whole group goes away | Move its members first. Then `docker compose down` on its machine, and delete it from `company.yaml` |

## How a request reaches its member

![The router passes a request for B to the group. The group puts A to sleep, wakes B, and passes the request on. When the group answers 503, or cannot be reached, the router asks the second copy.](../../docs/sleep-group.svg)

1. The key that the router adds says which member the request is for.
2. If the member is awake, the request passes at once.
3. If not, the request takes a turn. The oldest turn gets the next room. Idle members go to sleep first, the one unused
   for longest before the others.
4. If that is not enough, a busy member pauses: it goes to sleep with its requests, and gets a turn after those that
   already wait. Its streams stop for that time and then go on.
5. A busy member pauses only after a stay on the GPU that was as long as its own last sleep and wake together.
   Otherwise two busy models would push each other out without end.

A member stays awake until another one needs its memory. The members that are awake always fit the GPU.

Two limits of a pause. An answer that was paused usually continues with other words, as vLLM's answers can also differ
between two runs with other requests beside them. And a client with a time limit between two tokens needs one above the
length of a pause: up to 3.2 s in our test with four small models, more with larger ones.

| What the router gets | When | What the router does |
| --- | --- | --- |
| The model's answer | Also a 400 or 404 from the model | Passes it on |
| 503 at once | The member loads from disk, its server is frozen, or the load of another member needs its room. While the router has not asked the second copy yet, also when a busy member would have to pause or another member already waits for room | Asks the other copy |
| 500 or 502 | The server failed before the first part of its answer | Asks the other copy |
| No connection within 1 s | The machine is lost | Asks the other copy |
| 429 with `Retry-After` | The request waited for the whole limit | Passes it on |

An answer that has begun cannot move to another copy: it ends when its server fails. Each copy counts the wait limit from
the moment it gets the request. So a request that waits at one copy and is then passed on can wait longer than one limit.

## When a server fails

| Failure | How `tgs-gpu` notices | What it does |
| --- | --- | --- |
| The server or its engine process ends | At once | Starts it again, after 1 s, then 2 s, up to 1 minute after each failure |
| The server freezes with requests in progress | No metric of its engine changes for 4 s, also not after a test request at 2 s | Its waiting requests get 502 and new ones 503, so another copy answers them |
| It stays frozen | The same for 10 s | Stops it and starts it again. A server that makes progress before that just goes on |
| A sleep or a wake fails, or takes more than 10 s | The call itself | The same: a server in an unknown state could hold memory |

Members load side by side as far as they fit the GPU, and only in room that no other member needs. After a minute
without such room, a load takes a turn like a request.

One request that crashes its server is passed on once, so it can also stop the other copy. Limit the length of requests
in the vLLM flags, and set the alert for this case from [monitoring](../monitoring/README.md).
