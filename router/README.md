# Router

Traefik gives each deployment one host name, `<deployment>.<router.domain>`, and spreads its requests over the copies
in its copy list. Clients keep this name when the deployment changes tier.

1. On two machines, create `/etc/traefik/routes` and start `compose.yaml` beside `traefik.yaml`.
2. Install keepalived on both with `keepalived.example.conf`, so that one shared address always reaches a working
   instance.
3. Point the DNS name `*.<router.domain>` to the shared address.

`/etc/traefik/routes` is the copy list: one YAML file per deployment. `tgs sleep-group` writes the files of a sleep
group for you to copy there. For the deployments in its list, the scaler writes them through
[tgs-machine](../machine-helper/README.md#router-machine). For any other deployment, write the file by hand in the same
form.

Any client that reaches the router can call any deployment. Where that is too open, put your own access control in front
of it.

Only paths under `/v1/` pass. llama-swap's operator pages and vLLM's sleep calls stay unreachable from outside.

The files of a sleep group hold keys. Keep the folder readable by root only.
