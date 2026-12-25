# Router

Traefik gives each deployment one host name, `<deployment>.<router.domain>`. Clients keep this name when the deployment
changes its tier.

1. On two machines, copy the folder that `tgs files` wrote for the machine to `/etc/tiered-gpu-serving`, as on a [GPU
   machine](../docs/install.md#prepare-a-gpu-machine). Let only root read it, and create
   `/etc/tiered-gpu-serving/routes` if it is not there.
2. Start `compose.yaml` beside `traefik.yaml`.
3. Install keepalived on both with the same `keepalived.example.conf`, so that one shared address always reaches a
   working instance. When one is lost, clients connect again and reach the other one.
4. Point the DNS name `*.<router.domain>` to the shared address.

**You already run Traefik?** Use yours: version 3.8 or later, with `serversTransport` as in
[traefik.yaml](traefik.yaml). Its default `dialTimeout` of 30 s would make each client of a lost machine wait that long.

## Routes

A deployment has up to two files in `/etc/tiered-gpu-serving/routes`:

| File | Leads to | Written by |
| --- | --- | --- |
| `<name>.yaml` | Its sleeping copies | `tgs files`. You copy it |
| `<name>.copies.yaml` | Its copies with a GPU or a slice of their own, with their limit. This one comes first | `tgs apply` and the scaler, through [tgs-machine](../docs/install.md#let-tgs-start-copies) |

Traefik asks each copy every second whether it can answer. When an answer fails before its first part (500, 502, 503,
504, or no connection within 1 s), it asks another copy:

| The deployment has | A request that fails goes to | A request above the limit of its copies |
| --- | --- | --- |
| A main copy and a second copy in sleep groups | The second copy, which pauses a busy model if it must. If that copy fails too, once more to the main copy | Has no limit here: it waits for a turn |
| Copies of their own | These copies again, after 1 s, up to three attempts. By then, a copy that is down gets no requests | Gets 429 |
| Both | A sleeping copy | Goes to a sleeping copy too |

For this, Traefik keeps the body of a request in memory until the answer begins, so it refuses a body above
`router.max_body_mb` (32) with 413. An answer that has begun ends when its copy fails.

Traefik warns in its log that `errors.maxRequestBodyBytes` is -1. This is on purpose: the limit is checked before, and a
second one there would reserve its full size in memory for each request.

One failure loses requests: a whole container or machine hangs, but still accepts connections. Traefik takes it out of
the route within about 5 s. Requests that it accepted before that get no answer, so give your clients a time limit.

## Access

Any client that reaches the router can call any deployment. Two ways to limit that:

- Your existing gateway stays in front, and only it can reach port 80 of the router.
- vLLM checks a key when it gets `--api-key` in the record's `serving_flags`. `/health` and `/metrics` stay open.
  Every user of the GPU machine can read the key in its list of processes.

For HTTPS, add an entry point with your certificate to `traefik.yaml`, or end HTTPS at the gateway.

The keys that `tgs files` makes are not for clients. With them, the router tells a sleep group which member a request is
for, and the group refuses a request without a key.

Port 8080 has Traefik's API and metrics without a password, and the API shows those keys. Open it to the control machine
and Prometheus only. Docker opens published ports past the machine's own firewall rules, so put this limit in Docker's
`DOCKER-USER` chain or in the network's firewall.

Only paths under `/v1/` pass. vLLM's sleep calls stay unreachable from outside.
