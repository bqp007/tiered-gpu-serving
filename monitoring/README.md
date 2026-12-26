# Monitoring

Everything here reads metrics that vLLM, `tgs-gpu`, Traefik and NVIDIA's DCGM exporter already have. Nothing new runs.

1. Add the jobs of [scrape.example.yaml](scrape.example.yaml) to your Prometheus.
2. In Grafana, import [dashboard.json](dashboard.json) and choose your Prometheus.

The dashboard shows the utilization and the memory of all GPUs. For all deployments or for the ones you choose, it shows
requests, copies, waiting requests, time to first token, time to the full answer at the router, and refused or failed
requests. For the sleep groups, it also shows the wait for an awake member, the requests that second copies got, the
wakes and pauses, and the servers that ended.

| Setting | Rule |
| --- | --- |
| Scrape interval | At most a quarter of the window in the queries. For `rate(...[1m])` that is 15 seconds. With a slower scrape, use a longer window in `prometheus.queries` of `company.yaml` |
| Prometheus behind a login | Set `prometheus.token_file` in `company.yaml`. Its content is sent as a bearer token and read again for each query. Grafana's data source proxy works too: `https://<grafana>/api/datasources/proxy/uid/<uid>` with a service account token |
| Own certificate authority | Set the environment variable `SSL_CERT_FILE` for `tgs` |
| Other metric names | Set those of `prometheus.queries` that differ in `company.yaml` (Table 9 of the [reference](https://bqp007.github.io/tiered-gpu-serving/#r-company) has all six), and the panels of the dashboard |

Alerts worth having:

| Alert | Expression, or where to look |
| --- | --- |
| More than 1% of the requests on a deployment's route were refused in the last ten minutes | `sum by (router) (rate(traefik_router_requests_total{code=~"429\|503"}[10m])) / sum by (router) (rate(traefik_router_requests_total[10m])) > 0.01` |
| Two copies of a deployment ended within a minute, which one harmful request can cause | `count by (model_name) (increase(tgs_gpu_servers_ended_total[1m]) > 0) > 1` |
| A server was frozen | `increase(tgs_gpu_servers_frozen_total[10m]) > 0` |
| A copy has no free GPU | `no room` in the scaler's log |
