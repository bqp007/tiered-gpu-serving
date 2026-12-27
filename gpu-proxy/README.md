# tgs-gpu

`tgs-gpu` stands in front of the vLLM servers of one GPU. It is about 1,300 lines of Go without dependencies, in one
image with vLLM. `tgs files` writes its settings and its compose file.

| The GPU has | What `tgs-gpu` does |
| --- | --- |
| One model: a dedicated copy or a warm slice | Watches the server, and starts it again when it ends or freezes |
| Several models, its members: a sleep group | The same. The members in use are awake; the others sleep, with their weights in system RAM, and wake for their next request |

In both cases it checks the key of each request, and passes it on only to the model that the key belongs to.

**Its promise: a request does not wait longer than its team accepts, or gets an error that says what to do.** The limit
is `accepted_wait_s` in the deployment's record, 10 s when left out:

- In a sleep group, it limits the wait for a turn on the GPU. A wake takes 0.1 to 1.7 s alone on the GPU, and took up to
  4.2 s beside other models. For a stream, it also limits the wait inside vLLM: once a second, the streams that have no
  first part although their limit is over get HTTP 429. An awake server that makes no progress keeps its requests until
  it counts as frozen, so that the router can ask the other copy. An answer without a stream begins only when it is
  complete, so its wait inside vLLM has no limit.
- In a copy with a GPU of its own, it limits the queue inside vLLM. A request that would wait there longer gets HTTP 429
  at once. The wait follows from the requests before it, how many run at the same time, and how long the answers of the
  last minute ran.

## Set up two sleep groups

Two groups on two machines hold each other's second copies: when one is lost, the other one answers.

1. Give each group a GPU in `company.yaml` (`sleep_groups`). A member's team sets `may_share: true` in its record: without
   it, `tgs` refuses the record. Also set `tier: sleep_group`,
   `sleep_groups: [<main copy>, <second copy>]` and `awake_memory_gb`, the GPU memory for its weights and its KV cache.
   `tgs check` names a field that is missing.
2. [Prepare both GPU machines](../docs/install.md#prepare-a-gpu-machine), and copy the folders that `tgs files` wrote.
   Then, on each of them:

   ```sh
   docker compose -f /etc/tiered-gpu-serving/sleep-groups/<group>/compose.yaml up -d
   docker compose -f /etc/tiered-gpu-serving/sleep-groups/<group>/compose.yaml logs -f
   ```

   A member is ready when the log says `<member>: asleep after ... s`.
3. Copy the folders of the two [routers](../router/README.md).

`tgs` refuses a group that does not fit. For each member, it sets aside 2 GB of GPU memory, which a vLLM server keeps
while it sleeps, and 10 GB of system RAM on top of the weights. The RAM is for the processes of its vLLM server: vLLM
serves one model per server, so each member has its own. Both are settings (`placement.sleeping_memory_gb`,
`placement.server_ram_gb`). The seven measured models kept 0.8 to 4.0 GB of GPU memory, 1.8 GB on average. Raise the first
value to 4 when most members have a hybrid architecture, as Qwen3.5 and Qwen3.6 do.

| What | How |
| --- | --- |
| Names that clients send as `model` today | They keep working: the names in the record's `--served-model-name`, or else the model's own name |
| Keys of the clients | [Made by `tgs files`](../router/README.md#keys). `tgs-gpu` reads their hashes again within 2 seconds after a change, without a restart |
| Firewall | Docker opens published ports past the machine's own rules. Limit them to the routers, Prometheus and the control machine in Docker's `DOCKER-USER` chain |
| Secrets | Only `keys.json` on the control machine holds the keys. The GPU machines get their hashes. All files that `tgs files` writes are readable by their owner only |

## Change a sleep group

Edit the records, run `tgs files`, and copy the folders. A running group applies its new settings within 2 seconds. No
other member is restarted, and all keys stay.

| Change | What to do |
| --- | --- |
| A deployment joins | Copy the folder of one machine and wait for `asleep after` in its log. Then the other machine, then the routers. Last, change the client's address |
| A deployment leaves for another tier | [Change its tier](../controller/README.md#change-the-tier-of-a-deployment). The group keeps its sleeping copy as a backup, until you remove `sleep_groups` from the record |
| Other flags or another model | Copy the folder of one machine after the other. Answers in progress have the [restart limit](#the-restart-limit) to end, then the new server loads. The second copy answers meanwhile |
| Another image or port | The same, and `docker compose up -d` on one machine after the other. All members restart |
| The whole group goes away | Move its members first. Then `docker compose down` on its machine, and delete it from `company.yaml` |

## How a request reaches its member

![The router passes a request for B to the group. The group puts A to sleep, wakes B, and passes the request on. When the group answers 503, or cannot be reached, the router asks the second copy.](../docs/sleep-group.svg)

1. The key of the client says which member the request is for.
2. If the member is awake, the request passes at once.
3. If not, the request takes a turn. The oldest turn gets the next room. Idle members go to sleep first, the one unused
   for longest before the others.
4. If that is not enough, a busy member pauses: it goes to sleep with its requests, and gets a turn after those that
   already wait. Its streams stop for that time and then go on.
5. A busy member pauses only after a stay on the GPU that was as long as its own last sleep and wake together.
   Otherwise two busy models would push each other out without end.

A member stays awake until another one needs its memory. The members that are awake always fit the GPU.

The router asks the main copy of a deployment first, so that one should be awake before its next request. When nobody
waits and no second copy had a request in the last 15 s, main copies wake without a request, in free room or in that of
the second copies. The one used last comes first. This helps when the main copies of a group fit on its GPU together, so
choose the groups that way: `tgs check` names a group where they do not fit. While a main copy is away for longer, it
has a price: a second copy with less than one request in 15 s wakes again for each of them.

Two limits of a pause. An answer that was paused usually continues with other words, as vLLM's answers can also differ
between two runs with other requests beside them. And a client with a time limit between two tokens needs one above the
length of a pause: up to 7 s in our test with seven models and light traffic on one GPU, and up to 31 s when all of them
were busy.

When the group cannot answer in time, it tells the router whether to ask the other copy. The
[reference](https://bqp007.github.io/tiered-gpu-serving/#r-group) lists its answers and time limits.

An answer that has begun cannot move to another copy: it ends when its server fails. Each copy counts the accepted wait
from the moment it gets the request. So a request that waits at one copy and is then passed on can wait longer than one
accepted wait. A member that gets more requests than it can answer queues them inside vLLM: its streams get HTTP 429
when their accepted wait is over, and its answers without a stream wait without a limit. It needs its own GPU.

## The restart limit

When a server must stop in its place, for other flags, another model or another image, its answers in progress have
`restart_limit_s` to end. After that they are cut. Each team sets its own limit, 1 minute when left out. The operators set
the maximum, `max_restart_limit_s` in `company.yaml`, 5 minutes when left out.

| | What speaks for it | What it costs |
| --- | --- | --- |
| A longer limit | Long answers complete | The new version comes later. Until then only the second copy answers, or nobody if there is none. When the whole container restarts, the other members are away for as long |
| A shorter limit | The restart is over sooner | An answer that needs more time is cut, and its user sees an error |

A good value is a little above the time of the longest answer that is normal for the deployment.

The limit does not count when `tgs apply` or the scaler takes away a copy with a GPU of its own: that copy first leaves
the route, and then completes all its answers.

## When a server fails

`tgs-gpu` starts a server again when it or its engine process ends, when it stays frozen, and when a sleep or a wake
fails, because a server in an unknown state could hold memory. Until it has loaded, the other copy answers. A server
that makes progress again before the restart just goes on.

Members load side by side as far as they fit the GPU, and only in room that no other member needs. After a minute
without such room, a load takes a turn like a request.

One request that crashes its server is passed on once, so it can also stop the other copy. Limit the length of requests
in the vLLM flags, and set the alert for this case from [monitoring](../monitoring/README.md).
