# Router

Traefik gives each deployment one host name, `<deployment>.<router.domain>`, and spreads its requests over the copies
in its copy list. Clients keep this name when the deployment changes tier.

1. On two machines, create `/etc/traefik/routes` and start `compose.yaml` beside `traefik.yaml`.
2. Install keepalived on both with the same `keepalived.example.conf`, so that one shared address always reaches a
   working instance.
3. Point the DNS name `*.<router.domain>` to the shared address.

`/etc/traefik/routes` is the copy list: one YAML file per deployment. `tgs sleep-group` writes the files of a sleep
group for you to copy there. For the deployments in its list, the scaler writes them through
[tgs-machine](../machine-helper/README.md). For any other deployment, write the file by hand in the same
form.

## Access

Any client that reaches the router can call any deployment. Two ways to limit that:

- Your existing gateway stays in front, and only it can reach port 80 of the router.
- For a member of a sleep group, `clients_send_key` in `groups.yaml` makes clients send that member's key. A dedicated
  copy checks a key when its compose file sets vLLM's `--api-key`; `/health` and `/metrics` stay open for the scaler.

For HTTPS, add an entry point with your certificate to `traefik.yaml`, or end HTTPS at the gateway.

Port 8080 has Traefik's API and metrics without a password, and the API shows the keys of the sleep groups. Open it to
the scaler and Prometheus only. Docker opens published ports past the machine's own firewall rules, so put this limit in
Docker's `DOCKER-USER` chain or in the network's firewall.

Only paths under `/v1/` pass. llama-swap's operator pages and vLLM's sleep calls stay unreachable from outside.

The files of a sleep group hold keys. Keep the folder readable by root only.
