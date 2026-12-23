"""Behaviour of the report: pure builds from hand-made data, and one fake Prometheus run."""

import json
import math
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from tiered_gpu_serving import rules
from tiered_gpu_serving.report import GpuState, build_report, write_report
from tiered_gpu_serving.settings import (
    Capacity,
    Company,
    Deployment,
    GpuType,
    Machine,
    Placement,
    PlannedFloor,
    Prometheus,
    Queries,
    Router,
    Scaler,
    SleepGroup,
    Slice,
)

NOW = datetime(2027, 2, 1, 12, tzinfo=UTC)


def make_company(
    *,
    machines=None,
    scaler=None,
    placement=None,
    queries=None,
    url="http://127.0.0.1:1",
) -> Company:
    return Company(
        prometheus=Prometheus(url=url, queries=queries or Queries("rps_q", "progress_q", "util_q", "memory_q")),
        router=Router(domain="invented.internal", instances=()),
        gpu_types={
            "HX-80": GpuType(
                memory_gb=80,
                slices=(Slice("1g.10gb", 10), Slice("2g.20gb", 20), Slice("3g.40gb", 40)),
            )
        },
        machines=machines or {"rack-a": Machine("rack-a.internal", "HX-80", 4)},
        placement=placement or Placement(),
        scaler=scaler or Scaler(),
    )


def make_deployment(name: str, **changes) -> Deployment:
    base = Deployment(
        name=name,
        team="team-amber",
        model=f"invented/{name}",
        engine="vllm",
        gpu_type="HX-80",
        setup="shared_gpu",
        placed_on=("rack-a",),
        weights_gb=4.0,
        gpu_memory_gb=20.0,
        capacity=Capacity(rps=10, concurrent=16),
        needs_isolation=False,
        outage_accepted=True,
        accepted_wait_s=5.0,
        wake_time_s=0.3,
    )
    return replace(base, **changes)


def make_traffic(rps, in_progress=None) -> rules.Traffic:
    rps = [float(v) for v in rps]
    progress = [0.0] * len(rps) if in_progress is None else [float(v) for v in in_progress]
    return rules.Traffic(rps, progress)


def test_moves_have_expected_tiers_freed_memory_and_order():
    company = make_company(
        machines={
            "rack-a": Machine("rack-a.internal", "HX-80", 2),
            "rack-b": Machine("rack-b.internal", "HX-80", 2),
        }
    )
    deployments = {
        # Quiet enough to sleep; 74 GB today, 1 GB sleeping: frees 73 GB.
        "alpha-sleep": make_deployment(
            "alpha-sleep", team="team-amber", setup="shared_gpu", gpu_memory_gb=74.0, weights_gb=4.0
        ),
        # Busy but small enough for the smallest slice; 20 GB today, 10 GB slice: frees 10 GB.
        "beta-slice": make_deployment(
            "beta-slice", team="team-blue", setup="slice", gpu_memory_gb=20.0, weights_gb=4.0
        ),
        # Busy and too large to slice: tier 1, nothing freed, setup already matches.
        "gamma-dedicated": make_deployment(
            "gamma-dedicated",
            team="team-coral",
            setup="whole_gpu",
            gpu_memory_gb=74.0,
            weights_gb=30.0,
            placed_on=("rack-a", "rack-b"),
        ),
    }
    quiet = make_traffic([1.0] * 10 + [0.0] * 90)
    busy = make_traffic([5.0] * 100)
    report = build_report(
        company,
        deployments,
        {"alpha-sleep": quiet, "beta-slice": busy, "gamma-dedicated": busy},
        [GpuState("rack-a", 0, 0.2, 30.0)],
        NOW,
        {},
    )
    assert [m.name for m in report.moves] == ["alpha-sleep", "beta-slice", "gamma-dedicated"]
    by_name = {m.name: m for m in report.moves}
    assert [by_name[n].tier for n in ("alpha-sleep", "beta-slice", "gamma-dedicated")] == [3, 2, 1]
    assert [by_name[n].tier_name for n in ("alpha-sleep", "beta-slice", "gamma-dedicated")] == [
        "Sleep group",
        "Warm slice",
        "Dedicated",
    ]
    assert [by_name[n].freed_gb for n in ("alpha-sleep", "beta-slice", "gamma-dedicated")] == [73.0, 10.0, 0.0]
    assert [by_name[n].memory_held_gb for n in ("alpha-sleep", "beta-slice", "gamma-dedicated")] == [
        74.0,
        20.0,
        148.0,
    ]
    assert by_name["alpha-sleep"].answer == "accept / decline"  # shared_gpu matches no tier
    assert by_name["beta-slice"].answer == ""
    assert by_name["gamma-dedicated"].answer == ""
    assert report.missing == {}
    markdown = _markdown(report)
    assert "Missing inputs" not in markdown
    assert markdown.index("| alpha-sleep |") < markdown.index("| beta-slice |") < markdown.index("| gamma-dedicated |")


def test_pool_numbers_match_the_hand_worked_example():
    company = make_company(
        machines={
            "rack-a": Machine("rack-a.internal", "HX-80", 3),
            "rack-b": Machine("rack-b.internal", "HX-80", 3),
        },
        scaler=Scaler(deployments=()),
    )
    deployments = {
        # Tier 1, no outage accepted: floor 2, peak 20 RPS needs 3 copies at minute 0.
        "first-model": make_deployment(
            "first-model",
            setup="shared_gpu",
            weights_gb=30.0,
            gpu_memory_gb=7.0,
            outage_accepted=False,
            placed_on=("rack-a", "rack-b"),
        ),
        # Tier 1, outage accepted: floor 1, peak 20 RPS needs 3 copies at minute 1.
        "second-model": make_deployment(
            "second-model",
            setup="shared_gpu",
            weights_gb=30.0,
            gpu_memory_gb=7.0,
            outage_accepted=True,
            placed_on=("rack-a",),
        ),
    }
    traffic = {
        "first-model": make_traffic([20.0, 1.0, 1.0, 1.0]),
        "second-model": make_traffic([1.0, 20.0, 1.0, 1.0]),
    }
    gpus = [
        GpuState("rack-a", 0, 0.3, 8.0),
        GpuState("rack-a", 1, 0.3, 8.0),
        GpuState("rack-a", 2, 0.3, 0.4),
        GpuState("rack-b", 0, 0.3, 8.0),
        GpuState("rack-b", 1, 0.3, 8.0),
        GpuState("rack-b", 2, 0.3, 0.5),
    ]
    report = build_report(company, deployments, traffic, gpus, NOW, {})
    (pool,) = report.pools
    assert pool.gpu_type == "HX-80"
    assert pool.population == ("first-model", "second-model")
    # Minute 0: 3 + 1 = 4; minute 1: 2 + 3 = 5; other minutes: 2 + 1 = 3. Sum of peaks would be 6.
    assert pool.peak_gpus == 5
    # Four GPUs above 1 GB in use, minus the three copies placed today by the population.
    assert pool.fixed_gpus == 1
    # Only first-model's floor is covered, one copy on each of rack-a and rack-b.
    assert pool.headroom_gpus == 1
    assert pool.pool_gpus == 7
    assert pool.today_gpus == 6
    assert pool.difference == 1
    markdown = _markdown(report)
    assert "1 to add" in markdown
    assert "DevOps" in markdown


def test_missing_history_or_missing_field_is_listed_and_has_no_tier():
    company = make_company()
    deployments = {
        "silent-feed": make_deployment("silent-feed"),
        "unknown-field": make_deployment("unknown-field", outage_accepted=None),
    }
    quiet = make_traffic([1.0] * 10 + [0.0] * 90)
    nan = math.nan
    traffic = {
        "silent-feed": make_traffic([nan] * 100, [nan] * 100),
        "unknown-field": quiet,
    }
    report = build_report(company, deployments, traffic, [], NOW, {})
    assert report.missing["silent-feed"] == ("traffic history",)
    assert report.missing["unknown-field"] == ("outage_accepted",)
    by_name = {m.name: m for m in report.moves}
    assert by_name["silent-feed"].tier is None
    assert by_name["unknown-field"].tier is None
    assert by_name["silent-feed"].tier_name is None
    markdown = _markdown(report)
    assert "## Missing inputs" in markdown
    assert "silent-feed: traffic history" in markdown
    assert "unknown-field: outage_accepted" in markdown


def test_write_report_reads_prometheus_and_writes_the_file(tmp_path):
    queries_seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            expr = params["query"][0]
            queries_seen.append(expr)
            if parsed.path == "/api/v1/query_range":
                start = float(params["start"][0])
                end = float(params["end"][0])
                step = float(params["step"][0])
                count = round((end - start) / step) + 1
                values = [[start + i * step, "2" if expr == "rps_q" else "1"] for i in range(count)]
                result = [{"metric": {"model_name": "tally-model"}, "values": values}]
                payload = {"status": "success", "data": {"resultType": "matrix", "result": result}}
            elif parsed.path == "/api/v1/query":
                if expr == "avg_over_time((util_q)[14d:5m])":
                    result = [
                        {"metric": {"Hostname": "box-one", "gpu": "0"}, "value": [0, "0.25"]},
                        {"metric": {"Hostname": "not-in-company", "gpu": "0"}, "value": [0, "0.9"]},
                    ]
                elif expr == "memory_q":
                    result = [
                        {"metric": {"Hostname": "box-one", "gpu": "0"}, "value": [0, "12"]},
                        {"metric": {"Hostname": "not-in-company", "gpu": "0"}, "value": [0, "50"]},
                    ]
                else:
                    result = []
                payload = {"status": "success", "data": {"resultType": "vector", "result": result}}
            else:
                payload = {"status": "error", "error": "unknown call"}
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        company = make_company(
            machines={"box-one": Machine("box-one.internal", "HX-80", 4)},
            scaler=Scaler(deployments=("tally-model",)),
            url=f"http://127.0.0.1:{port}",
        )
        deployments = {"tally-model": make_deployment("tally-model", placed_on=("box-one",))}
        path = write_report(company, deployments, {}, tmp_path)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert "avg_over_time((util_q)[14d:5m])" in queries_seen
    assert "memory_q" in queries_seen
    markdown = path.read_text()
    assert "Provisional" not in markdown
    assert "Data window asked for: 28 days" in markdown
    assert "Cards counted: 1" in markdown
    assert "not-in-company" not in markdown
    assert "| tally-model | 1 | one warm copy |" in markdown


def test_the_report_counts_minutes_in_which_a_sleep_group_is_too_small():
    deployments = {name: make_deployment(name) for name in ("one", "two")}
    group = SleepGroup("pair", "rack-a", 0, 96.0, 8100, "image", {"one": 40.0, "two": 40.0})  # the pool is 78 GB
    traffic = {
        "one": make_traffic([1.0] + [0.0] * 99),
        "two": make_traffic([0.0] * 5 + [1.0] + [0.0] * 94),
    }
    report = build_report(make_company(), deployments, traffic, [], NOW, {"pair": group})
    assert report.groups[0].crowded_minutes == 5  # each stays active for 10 minutes: they overlap in minutes 5 to 9


def test_the_pool_counts_a_planned_floor_and_the_shortest_history():
    window = PlannedFloor(3, NOW + timedelta(days=1), NOW + timedelta(days=2))
    deployments = {
        "planned": make_deployment("planned", planned_floors=(window,)),
        "no-history": make_deployment("no-history"),
    }
    company = make_company(scaler=Scaler(deployments=("planned", "no-history")))
    report = build_report(company, deployments, {"planned": make_traffic([1.0] * 28 * 1440)}, [], NOW, {})
    assert report.pools[0].peak_gpus == 3 + 1
    assert report.found_minutes == 0 and report.provisional


def _markdown(report) -> str:
    from tiered_gpu_serving.report import render_markdown

    return render_markdown(report)
