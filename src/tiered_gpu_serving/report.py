"""Part 1: the weekly report. It measures and suggests; it changes nothing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import rules
from .prometheus import MINUTE, Client, PrometheusError
from .settings import Company, Deployment, SleepGroup
from .sleepgroup import pool_gb

MATCHING_TIER = {"whole_gpu": 1, "slice": 2, "sleep_group": 3}
EMPTY_TRAFFIC = rules.Traffic((), ())


@dataclass(frozen=True)
class GpuState:
    machine: str
    gpu: int
    utilization: float
    memory_gb: float


@dataclass(frozen=True)
class Move:
    name: str
    team: str
    average_rps: float
    peak_rps: float
    idle_share: float
    setup: str
    copies_today: int
    memory_held_gb: float | None
    tier: rules.Tier | None
    tier_name: str | None
    freed_gb: float | None
    answer: str
    answers: tuple[rules.Answer, ...]


@dataclass(frozen=True)
class PeakCopies:
    name: str
    copies_today: int
    copies_for_peak: int
    minutes_above_forecast: int | None


@dataclass(frozen=True)
class GroupRow:
    name: str
    members: tuple[str, ...]
    crowded_minutes: int  # the members active in the same minute do not fit awake together


@dataclass(frozen=True)
class FloorRow:
    name: str
    copies: int
    reason: str


@dataclass(frozen=True)
class PoolRow:
    gpu_type: str
    population: tuple[str, ...]
    peak_gpus: int
    fixed_gpus: int
    headroom_gpus: int
    pool_gpus: int
    today_gpus: int
    difference: int


@dataclass(frozen=True)
class Report:
    generated_at: datetime
    requested_days: int
    found_minutes: int
    provisional: bool
    gpus: tuple[GpuState, ...]
    moves: tuple[Move, ...]
    missing: dict[str, tuple[str, ...]]
    peak_copies: tuple[PeakCopies, ...]
    floors: tuple[FloorRow, ...]
    pools: tuple[PoolRow, ...]
    groups: tuple[GroupRow, ...]


def load_traffic(company: Company, deployments: dict[str, Deployment], now: datetime) -> dict[str, rules.Traffic]:
    client = Client(company.prometheus.url)
    prometheus = company.prometheus
    end = now.replace(second=0, microsecond=0)
    start = end - timedelta(days=company.placement.pool_history_days)
    label = prometheus.deployment_label
    rps = client.per_minute(prometheus.queries.requests_per_second, label, start, end)
    in_progress = client.per_minute(prometheus.queries.requests_in_progress, label, start, end)
    minutes = int((end - start) / MINUTE) + 1
    result: dict[str, rules.Traffic] = {}
    for name in deployments:
        known_rps = rps.get(name, [math.nan] * minutes)
        known_progress = in_progress.get(name, [math.nan] * minutes)
        result[name] = rules.Traffic(known_rps, known_progress)
    return result


def load_gpus(company: Company, now: datetime) -> list[GpuState]:
    client = Client(company.prometheus.url)
    prometheus = company.prometheus
    utilization_expr = f"avg_over_time(({prometheus.queries.gpu_utilization})[{company.placement.history_days}d:5m])"
    utilization_samples = client.query(utilization_expr)
    memory_samples = client.query(prometheus.queries.gpu_memory_used_gb)
    values: dict[tuple[str, int], dict[str, float]] = {}
    for sample, field in (
        *((sample, "utilization") for sample in utilization_samples),
        *((sample, "memory_gb") for sample in memory_samples),
    ):
        machine = sample.labels.get(prometheus.machine_label)
        gpu_text = sample.labels.get(prometheus.gpu_label)
        if machine is None or gpu_text is None:
            raise PrometheusError(
                f"GPU result needs labels {prometheus.machine_label!r} and {prometheus.gpu_label!r}: {sample.labels}"
            )
        if machine not in company.machines:
            continue
        try:
            gpu = int(gpu_text)
        except ValueError as error:
            raise PrometheusError(f"GPU label {prometheus.gpu_label!r} is not a number: {gpu_text!r}") from error
        values.setdefault((machine, gpu), {})[field] = sample.value
    return [
        GpuState(
            machine=machine,
            gpu=gpu,
            utilization=readings.get("utilization", math.nan),
            memory_gb=readings.get("memory_gb", math.nan),
        )
        for (machine, gpu), readings in sorted(values.items())
    ]


def write_report(
    company: Company, deployments: dict[str, Deployment], groups: dict[str, SleepGroup], out: Path
) -> Path:
    now = datetime.now(UTC)
    traffic = load_traffic(company, deployments, now)
    gpus = load_gpus(company, now)
    report = build_report(company, deployments, traffic, gpus, now, groups)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    path.write_text(render_markdown(report))
    return path


def build_report(
    company: Company,
    deployments: dict[str, Deployment],
    traffic: dict[str, rules.Traffic],
    gpus: list[GpuState] | tuple[GpuState, ...],
    now: datetime,
    groups: dict[str, SleepGroup],
) -> Report:
    load = company.scaler.add_at_load
    recent = {name: _recent(traffic.get(name, EMPTY_TRAFFIC), company.placement.history_days) for name in deployments}
    full = {name: traffic.get(name, EMPTY_TRAFFIC) for name in deployments}
    known_gpus = tuple(sorted((g for g in gpus if g.machine in company.machines), key=lambda g: (g.machine, g.gpu)))
    suggestions = {
        name: rules.suggest_tier(d, recent[name], company.gpu_types[d.gpu_type], company.placement, load)
        for name, d in deployments.items()
    }
    moves = [_move(company, deployments[name], recent[name], suggestions[name]) for name in deployments]
    moves.sort(key=lambda m: (m.freed_gb is None, -(m.freed_gb if m.freed_gb is not None else 0.0), m.name))
    missing = {
        name: tuple(dict.fromkeys(suggestions[name].missing)) for name in deployments if suggestions[name].missing
    }
    requested_minutes = company.placement.pool_history_days * 24 * 60
    peak_copies = tuple(
        _peak_copies(deployments[name], recent[name], load)
        for name in deployments
        if suggestions[name].tier in (1, 2) and deployments[name].capacity is not None
    )
    floor_names = sorted(
        {name for name, suggestion in suggestions.items() if suggestion.tier == 1} | set(company.scaler.deployments)
    )
    floors: dict[str, rules.Floor] = {}
    for name in floor_names:
        floors[name] = rules.measured_floor(deployments[name], recent[name], load)
    # The pool size is as good as the shortest history behind it.
    history = [full[name].known_minutes for name in floor_names or deployments]
    found_minutes = min([requested_minutes, *history])
    floor_rows = tuple(FloorRow(name, floors[name].copies, floors[name].reason) for name in floor_names)
    return Report(
        generated_at=now,
        requested_days=company.placement.pool_history_days,
        found_minutes=found_minutes,
        provisional=found_minutes < requested_minutes,
        gpus=known_gpus,
        moves=tuple(moves),
        missing=missing,
        peak_copies=peak_copies,
        floors=floor_rows,
        pools=_pools(company, deployments, full, suggestions, known_gpus, floors, load, now),
        groups=tuple(_group_row(company, group, full) for group in groups.values()),
    )


def _recent(traffic: rules.Traffic, days: int) -> rules.Traffic:
    keep = days * 24 * 60
    if len(traffic.rps) <= keep:
        return traffic
    return rules.Traffic(traffic.rps[-keep:], traffic.in_progress[-keep:])


def _move(company: Company, deployment: Deployment, traffic: rules.Traffic, suggestion: rules.Suggestion) -> Move:
    copies = len(deployment.placed_on)
    held = copies * deployment.gpu_memory_gb if deployment.gpu_memory_gb is not None else None
    freed = _freed(company, deployment, traffic, suggestion, held)
    matching = MATCHING_TIER.get(deployment.setup)
    answer = "accept / decline" if suggestion.tier is not None and matching != suggestion.tier else ""
    return Move(
        name=deployment.name,
        team=deployment.team,
        average_rps=traffic.average_rps,
        peak_rps=traffic.peak_rps,
        idle_share=rules.idle_share(traffic, company.placement.idle_after_minutes),
        setup=deployment.setup,
        copies_today=copies,
        memory_held_gb=held,
        tier=suggestion.tier,
        tier_name=rules.TIER_NAMES[suggestion.tier] if suggestion.tier is not None else None,
        freed_gb=freed,
        answer=answer,
        answers=suggestion.sleep_test + suggestion.slice_test,
    )


def _freed(
    company: Company,
    deployment: Deployment,
    traffic: rules.Traffic,
    suggestion: rules.Suggestion,
    held: float | None,
) -> float | None:
    if held is None or suggestion.tier is None:
        return None
    if suggestion.tier == 1:
        return 0.0
    copies = 1
    if suggestion.tier == 3:
        kept = company.placement.sleeping_memory_gb
    else:
        slices = company.gpu_types[deployment.gpu_type].slices
        selected = next((s for s in slices if s.profile == suggestion.slice_profile), None)
        if selected is None:
            raise ValueError(f"{deployment.name}: tier 2 suggestion has no slice {suggestion.slice_profile!r}")
        kept = selected.memory_gb
        if deployment.capacity is None:
            return None
        copies = _peak_copies(deployment, traffic, company.scaler.add_at_load).copies_for_peak
    return max(0.0, held - copies * kept)


def _peak_copies(deployment: Deployment, traffic: rules.Traffic, load: float) -> PeakCopies:
    capacity = deployment.capacity
    if capacity is None:
        raise ValueError(f"{deployment.name}: peak copies need capacity")
    demands = [
        rules.demand(rps, progress, capacity) for rps, progress in zip(traffic.rps, traffic.in_progress, strict=True)
    ]
    known = [value for value in demands if not math.isnan(value)]
    highest = max(known, default=0.0)
    no_outage = 2 if deployment.outage_accepted is False else 1
    copies = max(1, no_outage, rules.copies_for(highest, load))
    forecast = deployment.forecast_peak_rps
    above = None if forecast is None else sum(rps > forecast for rps in traffic.rps)
    return PeakCopies(deployment.name, len(deployment.placed_on), copies, above)


def _group_row(company: Company, group: SleepGroup, traffic: dict[str, rules.Traffic]) -> GroupRow:
    active = [
        [cap if busy else 0.0 for busy in rules.active_minutes(traffic[name], company.placement.idle_after_minutes)]
        for name, cap in group.member_cap_gb.items()
    ]
    pool = pool_gb(company, group)
    return GroupRow(group.name, tuple(group.member_cap_gb), sum(sum(caps) > pool for caps in zip(*active, strict=True)))


def _pools(
    company: Company,
    deployments: dict[str, Deployment],
    full_traffic: dict[str, rules.Traffic],
    suggestions: dict[str, rules.Suggestion],
    gpus: tuple[GpuState, ...],
    floors: dict[str, rules.Floor],
    load: float,
    now: datetime,
) -> tuple[PoolRow, ...]:
    if company.scaler.deployments:
        population_names = sorted(set(company.scaler.deployments))
    else:
        population_names = sorted(name for name, s in suggestions.items() if s.tier == 1)
    rows: list[PoolRow] = []
    for gpu_type in company.gpu_types:
        machines = {name: m for name, m in company.machines.items() if m.gpu_type == gpu_type}
        if not machines:
            continue
        population = [
            deployments[name]
            for name in population_names
            if name in deployments and deployments[name].gpu_type == gpu_type
        ]
        peak = max(_peak_gpus(population, full_traffic, floors, load), _planned_gpus(population, floors, now))
        used = sum(1 for g in gpus if g.machine in machines and g.memory_gb > 1)
        held = sum(len(d.placed_on) * d.gpus_per_copy for d in population)
        fixed = max(0, used - held)
        covered = [d for d in population if company.scaler.headroom_scope == "all" or d.outage_accepted is False]
        headroom = 0
        for machine in machines:
            on_machine = 0
            for deployment in covered:
                copies_here = deployment.placed_on.count(machine)
                on_machine += min(copies_here, floors[deployment.name].copies) * deployment.gpus_per_copy
            headroom = max(headroom, on_machine)
        pool_size = peak + fixed + headroom
        today = sum(m.gpus for m in machines.values())
        rows.append(
            PoolRow(
                gpu_type=gpu_type,
                population=tuple(d.name for d in population),
                peak_gpus=peak,
                fixed_gpus=fixed,
                headroom_gpus=headroom,
                pool_gpus=pool_size,
                today_gpus=today,
                difference=pool_size - today,
            )
        )
    return tuple(rows)


def _peak_gpus(
    population: list[Deployment],
    full_traffic: dict[str, rules.Traffic],
    floors: dict[str, rules.Floor],
    load: float,
) -> int:
    if not population:
        return 0
    minutes = max((len(full_traffic.get(d.name, EMPTY_TRAFFIC).rps) for d in population), default=0)
    minutes = max(minutes, 1)
    peak = 0
    for minute in range(minutes):
        total = 0
        for deployment in population:
            floor = floors[deployment.name].copies
            traffic = full_traffic.get(deployment.name, EMPTY_TRAFFIC)
            if deployment.capacity is None or minute >= len(traffic.rps):
                copies = floor
            else:
                work = rules.demand(traffic.rps[minute], traffic.in_progress[minute], deployment.capacity)
                copies = floor if math.isnan(work) else max(floor, rules.copies_for(work, load))
            total += deployment.gpus_per_copy * copies
        peak = max(peak, total)
    return peak


def _planned_gpus(population: list[Deployment], floors: dict[str, rules.Floor], now: datetime) -> int:
    """GPUs that the floors take at the start of the largest planned window still to come."""
    starts = [planned.start for d in population for planned in d.planned_floors if planned.end > now]
    totals = [
        sum(rules.floor_at(floors[d.name].copies, d, start) * d.gpus_per_copy for d in population) for start in starts
    ]
    return max(totals, default=0)


def render_markdown(report: Report) -> str:
    lines = [
        f"# Weekly GPU report: {report.generated_at.date().isoformat()}",
        "",
        f"- Date: {report.generated_at.date().isoformat()}",
        f"- Data window asked for: {report.requested_days} days",
        f"- Data found: {report.found_minutes} minutes ({report.found_minutes / 1440:.1f} days)",
    ]
    if report.provisional:
        lines.append(f"- Provisional: under {report.requested_days} days of data")
    utilizations = [g.utilization for g in report.gpus if not math.isnan(g.utilization)]
    average = sum(utilizations) / len(utilizations) if utilizations else 0.0
    under = sum(1 for value in utilizations if value < 0.10)
    lines += [
        "",
        "## Cards",
        "",
        f"- Cards counted: {len(report.gpus)}",
        f"- Average utilization: {average:.1%}",
        f"- Cards under 10% utilization: {under}",
        "",
        "| Machine | GPU | Utilization | Memory used |",
        "| --- | --- | --- | --- |",
    ]
    for gpu in report.gpus:
        lines.append(f"| {gpu.machine} | {gpu.gpu} | {_percent(gpu.utilization)} | {_gb(gpu.memory_gb)} |")
    lines += [
        "",
        "## Suggested moves",
        "",
        "| Deployment | Team | Average RPS | Peak RPS | Idle share | Setup today | Memory held | Suggested tier "
        "| Freed GPU memory | Answer |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for move in report.moves:
        lines.append(
            f"| {move.name} | {move.team} | {_number(move.average_rps)} | {_number(move.peak_rps)} "
            f"| {_percent(move.idle_share)} | {move.setup} | {_gb(move.memory_held_gb)} "
            f"| {move.tier_name or 'none'} | {_gb(move.freed_gb)} | {move.answer} |"
        )
    lines += ["", "### Test answers", ""]
    for move in report.moves:
        lines.append(f"**{move.name}**")
        for answer in move.answers:
            lines.append(f"- {answer.question}: {_yes_no(answer.passed)}; {answer.detail}")
        lines.append("")
    if report.missing:
        lines += ["## Missing inputs", ""]
        for name, fields in report.missing.items():
            lines.append(f"- {name}: {', '.join(fields)}")
        lines.append("")
    lines += [
        "## Copies for the measured peak",
        "",
        "| Deployment | Copies today | Copies for peak | Minutes above the forecast peak |",
        "| --- | --- | --- | --- |",
    ]
    for row in report.peak_copies:
        above = "unknown" if row.minutes_above_forecast is None else row.minutes_above_forecast
        lines.append(f"| {row.name} | {row.copies_today} | {row.copies_for_peak} | {above} |")
    lines += [
        "",
        "## Floors",
        "",
        "| Deployment | Copies | Reason |",
        "| --- | --- | --- |",
    ]
    for floor in report.floors:
        lines.append(f"| {floor.name} | {floor.copies} | {floor.reason} |")
    lines += [
        "",
        "## Pool per GPU type",
        "",
        "| GPU type | Population | Highest aggregate demand | Fixed GPUs | Headroom | Pool size | GPUs today "
        "| Difference |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for pool in report.pools:
        population = ", ".join(pool.population) if pool.population else "none"
        lines.append(
            f"| {pool.gpu_type} | {population} | {pool.peak_gpus} | {pool.fixed_gpus} | {pool.headroom_gpus} "
            f"| {pool.pool_gpus} | {pool.today_gpus} | {_difference(pool.difference)} |"
        )
    lines += [
        "",
        "Fixed GPUs are those with more than 1 GB in use when this report was written, without the population's. Count "
        "MIG GPUs and sleep groups that were empty at that moment yourself. DevOps decides the pool size.",
        "",
    ]
    if report.groups:
        lines += [
            "## Sleep groups",
            "",
            "| Group | Members | Minutes in which the active members do not fit awake together |",
            "| --- | --- | --- |",
        ]
        lines += [f"| {row.name} | {', '.join(row.members)} | {row.crowded_minutes} |" for row in report.groups]
        lines += ["", "Above 0, requests waited for other members to become idle. Move a member out of the group.", ""]
    return "\n".join(lines)


def _number(value: float) -> str:
    if math.isnan(value):
        return "unknown"
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def _percent(value: float) -> str:
    if math.isnan(value):
        return "unknown"
    return f"{value:.1%}"


def _gb(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "unknown"
    return f"{_number(value)} GB"


def _yes_no(value: bool | None) -> str:
    return "unknown" if value is None else ("yes" if value else "no")


def _difference(value: int) -> str:
    if value > 0:
        return f"{value} to add"
    if value < 0:
        return f"{-value} to return"
    return "no change"
