# Monitoring

Everything here reads metrics that vLLM, Traefik and NVIDIA's DCGM exporter already have. Nothing new runs.

1. Add the jobs of [scrape.example.yaml](scrape.example.yaml) to your Prometheus.
2. In Grafana, import [dashboard.json](dashboard.json) and choose your Prometheus.

The dashboard shows, for all deployments or for the ones you choose: GPU utilization and memory, requests, copies,
waiting requests, time to first token, time to the full answer at the router, and refused or failed requests.

| Setting | Rule |
| --- | --- |
| Scrape interval | At most a quarter of the window in the queries. For `rate(...[1m])` that is 15 seconds. With a slower scrape, use a longer window in `company.yaml` |
| Prometheus behind a login | Set `prometheus.token_file` in `company.yaml`. Its content is sent as a bearer token and read again for each query. Grafana's data source proxy works too: `https://<grafana>/api/datasources/proxy/uid/<uid>` with a service account token |
| Own certificate authority | Set the environment variable `SSL_CERT_FILE` for `tgs` |
| Other metric names | Change the four queries in `company.yaml` |

Alerts worth having: a deployment without a copy, `code="429"` above zero for ten minutes, and a `no room` line in the
scaler's log.
