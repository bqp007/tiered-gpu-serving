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
| `<name>.copies.yaml` | Its copies with a GPU or a slice of their own. This one comes first | `tgs apply` and the scaler, through [tgs-machine](../docs/install.md#let-tgs-start-copies) |

Traefik asks each copy every second whether it can answer. When an answer fails before its first part (500, 502, 503,
504, or no connection within 1 s), it asks another copy:

| The deployment has | A request that fails goes to |
| --- | --- |
| A main copy and a second copy in sleep groups | The second copy, which pauses a busy model if it must. If that copy fails too, once more to the main copy |
| Copies of its own | These copies again, after 1 s, up to three attempts. By then, a copy that is down gets no requests |
| Both | A sleeping copy |

Copies of its own that are full say so in their health check, so requests go to those with room. When all are full, the
request goes to a sleeping copy. Without one, the client gets 429.

For this, Traefik keeps the body of a request in memory until the answer begins, so it refuses a body above
`router.max_body_mb` (32) with 413. An answer that has begun ends when its copy fails.

Traefik warns in its log that `errors.maxRequestBodyBytes` is -1. This is on purpose: the limit is checked before, and a
second one there would reserve its full size in memory for each request.

One failure loses requests: a whole container or machine hangs, but still accepts connections. Traefik takes it out of
the route within about 5 s. Requests that it accepted before that get no answer, so give your clients a time limit.

## Keys

Each deployment has a key of its own. A client sends it as `Authorization: Bearer <key>`, as OpenAI's clients do with their
`api_key`. The router passes it on, and [`tgs-gpu`](../gpu-proxy/README.md) checks it in front of each copy. A request
without the right key gets 401.

| Where | What is there |
| --- | --- |
| Control machine, `out/machines/keys.json` | The keys, as a list for each deployment. `tgs files` makes the first one, and keeps those that exist. Only the operators can read this file |
| GPU machines, `/etc/tiered-gpu-serving/keys/keys.json` | The SHA-256 of each key |

- **Give a team its key** through your store for secrets. It opens the team's own deployment and no other one.
- **Change a key** without an interruption: add a second key of at least 16 characters to the list, run `tgs files` and
  copy the folders of the GPU machines. Move the clients to it, then delete the old key in the same way. `tgs-gpu` reads
  the file again within 2 seconds, and restarts nothing.
- **A deployment without a record** loses its key with the next `tgs files`.
- A [compose file of a team's own](../docs/install.md#a-compose-file-of-your-own) has no `tgs-gpu` in front. Its server
  checks a key itself, if the team wants one.

## HTTPS

Without HTTPS, everybody on the way between a client and the router can read the keys. On each router machine:

1. Put a certificate for `*.<router.domain>` in `/etc/tiered-gpu-serving/certificates/`, as `router.crt` and `router.key`.
2. Copy [certificate.example.yaml](certificate.example.yaml) to `/etc/tiered-gpu-serving/routes/certificate.yaml`.

Port 443 then serves the same routes as port 80. Two rules:

- **After a renewal, copy `certificate.yaml` there again.** Traefik reads the certificate when this file changes.
- **When all clients use HTTPS, close port 80:** delete the entry point `web` from `traefik.yaml`, and the port from
  `compose.yaml`. A redirect is not enough, because the client has already sent its key by then.

If your gateway ends HTTPS, it can call port 80, as long as nobody else can listen between the two. The same is true from
the router to the GPU machines: this part is plain HTTP, so keep it in a private network.

## Access

If you have a gateway, it can stay in front: let only the gateway reach the router.

Port 8080 has Traefik's API and metrics without a password. Open it to the control machine and Prometheus only. Docker
opens published ports past the machine's own firewall rules, so put this limit in Docker's `DOCKER-USER` chain or in the
network's firewall.

Only paths under `/v1/` pass. vLLM's sleep calls stay unreachable from outside.
