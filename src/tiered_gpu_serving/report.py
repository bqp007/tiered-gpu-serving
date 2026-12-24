"""The weekly report. It measures and suggests; it changes nothing, and no other module needs it."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import prometheus, rules
from .settings import Company, Deployment, SleepGroup, pool_gb

SETUP_NAMES = {
    "whole_gpu": "Dedicated",
    "slice": "Warm slice",
    "sleep_group": "Sleep group",
    "shared_gpu": "shared GPU",
}
IN_USE_GB = 1.0  # a GPU with less has no model on it


@dataclass(frozen=True)
class Gpu:
    machine: str
    number: int
    utilization: float  # 0 to 1; nan: unknown
    memory_gb: float


@dataclass(frozen=True)
class Move:
    deployment: Deployment
    traffic: rules.Traffic
    suggestion: rules.Suggestion
    held_gb: float | None  # by all copies today; None: a field of the record is missing
    peak_copies: int | None
    freed_gb: float | None


@dataclass(frozen=True)
class Pool:
    gpu_type: str
    deployments: tuple[str, ...]
    peak: int  # GPUs for the highest demand of all its deployments together
    fixed: int  # GPUs in use by everything else
    headroom: int  # GPUs to restart the covered floors after the worst machine failure
    today: int

    @property
    def size(self) -> int:
        return self.peak + self.fixed + self.headroom


@dataclass(frozen=True)
class Report:
    now: datetime
    days_asked: int
    minutes_found: int
    gpus: list[Gpu]
    moves: list[Move]
    floors: dict[str, rules.Floor]
    pools: list[Pool]
    crowded_minutes: dict[str, int]  # per sleep group: the active members do not fit awake together


def write_report(
    company: Company, deployments: dict[str, Deployment], groups: dict[str, SleepGroup], out: Path
) -> Path:
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    traffic = prometheus.traffic(company, deployments, now - timedelta(company.placement.pool_history_days), now)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    path.write_text(render(build_report(company, deployments, groups, traffic, read_gpus(company), now)))
    return path


def read_gpus(company: Company) -> list[Gpu]:
    source, client = company.prometheus, prometheus.Client(company.prometheus)
    labels = (source.machine_label, source.gpu_label)
    days = company.placement.history_days
    utilization = client.now(f"avg_over_time(({source.queries.gpu_utilization})[{days}d:5m])", *labels)
    memory = client.now(source.queries.gpu_memory_used_gb, *labels)
    found = sorted((machine, int(gpu)) for machine, gpu in utilization | memory if machine in company.machines)
    return [
        Gpu(machine, gpu, utilization.get((machine, str(gpu)), math.nan), memory.get((machine, str(gpu)), math.nan))
        for machine, gpu in found
    ]


def build_report(
    company: Company,
    deployments: dict[str, Deployment],
    groups: dict[str, SleepGroup],
    traffic: dict[str, rules.Traffic],
    gpus: list[Gpu],
    now: datetime,
) -> Report:
    placement, load = company.placement, company.scaler.add_at_load
    recent = {name: traffic[name].last(placement.history_days * 1440) for name in deployments}
    moves = [_move(company, d, recent[name]) for name, d in deployments.items()]
    moves.sort(key=lambda m: (-(m.freed_gb or 0), m.deployment.name))
    dedicated = {m.deployment.name for m in moves if m.suggestion.tier == "whole_gpu"}
    pooled = sorted(set(company.scaler.deployments) or dedicated)
    floors = {n: rules.measured_floor(deployments[n], recent[n], load) for n in sorted(dedicated | set(pooled))}
    asked = placement.pool_history_days * 1440
    return Report(
        now=now,
        days_asked=placement.pool_history_days,
        # The pool size is as good as the shortest history behind it.
        minutes_found=min([asked, *(traffic[name].known_minutes for name in pooled or deployments)]),
        gpus=gpus,
        moves=moves,
        floors=floors,
        pools=[
            _pool(company, gpu_type, [deployments[n] for n in pooled], traffic, gpus, floors, now)
            for gpu_type in sorted({machine.gpu_type for machine in company.machines.values()})
        ],
        crowded_minutes={name: _crowded_minutes(company, group, traffic) for name, group in groups.items()},
    )


def _move(company: Company, d: Deployment, traffic: rules.Traffic) -> Move:
    load = company.scaler.add_at_load
    suggestion = rules.suggest_tier(d, traffic, company.gpu_types[d.gpu_type], company.placement, load)
    peak_copies = None
    if d.capacity is not None:
        highest = max((v for v in traffic.demands(d.capacity) if not math.isnan(v)), default=0.0)
        peak_copies = max(rules.least_copies(d), rules.copies_for(highest, load))
    held = None if d.gpu_memory_gb is None else len(d.placed_on) * d.gpu_memory_gb
    kept = None
    if suggestion.tier == "whole_gpu":
        kept = held
    elif suggestion.tier == "sleep_group":
        kept = company.placement.sleeping_memory_gb
    elif suggestion.slice is not None and peak_copies is not None:
        kept = peak_copies * suggestion.slice.memory_gb
    freed = None if held is None or kept is None else max(0.0, held - kept)
    return Move(d, traffic, suggestion, held, peak_copies, freed)


def _crowded_minutes(company: Company, group: SleepGroup, traffic: dict[str, rules.Traffic]) -> int:
    awake_gb = [
        [cap if active else 0.0 for active in rules.active_minutes(traffic[name], company.placement.idle_after_minutes)]
        for name, cap in group.member_cap_gb.items()
    ]
    return sum(sum(caps) > pool_gb(company, group) for caps in zip(*awake_gb, strict=True))


def _pool(
    company: Company,
    gpu_type: str,
    pooled: list[Deployment],
    traffic: dict[str, rules.Traffic],
    gpus: list[Gpu],
    floors: dict[str, rules.Floor],
    now: datetime,
) -> Pool:
    machines = {name: m for name, m in company.machines.items() if m.gpu_type == gpu_type}
    members = [d for d in pooled if d.gpu_type == gpu_type]
    in_use = sum(g.machine in machines and g.memory_gb > IN_USE_GB for g in gpus)
    covered = [d for d in members if rules.covered(company, d)]
    lost = [
        sum(
            rules.lost_floor_copies({m: d.placed_on.count(m) for m in machines}, failed, floors[d.name].copies)
            * d.gpus_per_copy
            for d in covered
        )
        for failed in machines
    ]
    return Pool(
        gpu_type=gpu_type,
        deployments=tuple(d.name for d in members),
        peak=max(_peak_gpus(members, traffic, floors, company.scaler.add_at_load), _planned_gpus(members, floors, now)),
        fixed=max(0, in_use - sum(len(d.placed_on) * d.gpus_per_copy for d in members)),
        headroom=max(lost),
        today=sum(m.gpus for m in machines.values()),
    )


def _peak_gpus(
    members: list[Deployment], traffic: dict[str, rules.Traffic], floors: dict[str, rules.Floor], load: float
) -> int:
    per_deployment = []
    for d in members:
        floor, history = floors[d.name].copies, traffic[d.name]
        demands = history.demands(d.capacity) if d.capacity else [math.nan] * len(history.rps)
        copies = [floor if math.isnan(v) else max(floor, rules.copies_for(v, load)) for v in demands]
        per_deployment.append([count * d.gpus_per_copy for count in copies])
    return max(map(sum, zip(*per_deployment, strict=True)), default=0)


def _planned_gpus(members: list[Deployment], floors: dict[str, rules.Floor], now: datetime) -> int:
    """GPUs that the floors take at the start of the largest planned window still to come."""
    starts = [planned.start for d in members for planned in d.planned_floors if planned.end > now]
    return max(
        (sum(rules.floor_at(floors[d.name].copies, d, at) * d.gpus_per_copy for d in members) for at in starts),
        default=0,
    )


# --- Markdown ---------------------------------------------------------------


def render(report: Report) -> str:
    known = [g.utilization for g in report.gpus if not math.isnan(g.utilization)]
    average = sum(known) / len(known) if known else math.nan
    days = report.minutes_found / 1440
    lines = [
        f"# Weekly GPU report: {report.now.date()}",
        "",
        f"- History: {days:.1f} of {report.days_asked} days{'' if days >= report.days_asked else ' (provisional)'}",
        f"- GPUs: {len(report.gpus)}, average utilization {_percent(average)}, {sum(v < 0.1 for v in known)} under 10%",
        *_table(
            ["Machine", "GPU", "Utilization", "Memory used"],
            [[g.machine, g.number, _percent(g.utilization), _gb(g.memory_gb)] for g in report.gpus],
        ),
        "## Suggested moves",
        *_table(
            ["Deployment", "Team", "Average RPS", "Peak RPS", "Peak over forecast", "Copies today",
             "Copies for the peak", "Memory held", "Setup today", "Suggested", "Frees", "Answer"],
            [_move_row(move) for move in report.moves],
        ),
        "Why:",
        "",
    ]  # fmt: skip
    for move in report.moves:
        lines.append(f"- **{move.deployment.name}**")
        for answer in move.suggestion.sleep_test + move.suggestion.slice_test:
            result = "unknown" if answer.passed is None else "yes" if answer.passed else "no"
            lines.append(f"  - {answer.question}: {result} ({answer.detail})")
        if move.suggestion.missing:
            lines.append(f"  - No suggestion yet. Missing: {', '.join(move.suggestion.missing)}")
    lines += [
        "",
        "## Pool size",
        *_table(
            ["GPU type", "Deployments", "Highest demand", "Fixed", "Headroom", "Pool size", "GPUs today", "Difference"],
            [
                [p.gpu_type, ", ".join(p.deployments), p.peak, p.fixed, p.headroom, p.size, p.today, p.size - p.today]
                for p in report.pools
            ],
        ),
        f"Fixed GPUs had more than {IN_USE_GB:g} GB in use when this report was written and belong to no deployment "
        "listed here. Add MIG GPUs and sleep groups that were empty at that moment yourself.",
        *_table(["Deployment", "Floor", "Reason"], [[n, f.copies, f.reason] for n, f in report.floors.items()]),
    ]
    if report.crowded_minutes:
        lines += [
            "## Sleep groups",
            *_table(["Group", "Minutes in which requests waited for room"], report.crowded_minutes.items()),
            "The active members did not fit awake together in these minutes. Move a member out of a group far above 0.",
            "",
        ]
    return "\n".join(lines)


def _move_row(move: Move) -> list[object]:
    d, tier = move.deployment, move.suggestion.tier
    over = "unknown"
    if d.forecast_peak_rps:
        over = _percent(move.traffic.peak_rps / d.forecast_peak_rps)
    return [
        d.name, d.team, f"{move.traffic.average_rps:.2f}", f"{move.traffic.peak_rps:.2f}", over, len(d.placed_on),
        "unknown" if move.peak_copies is None else move.peak_copies, _gb(move.held_gb), SETUP_NAMES[d.setup],
        "unknown" if tier is None else SETUP_NAMES[tier], _gb(move.freed_gb),
        "accept / decline" if tier not in (None, d.setup) else "",
    ]  # fmt: skip


def _table(header: list[str], rows: Iterable[Iterable[object]]) -> list[str]:
    return ["", *(f"| {' | '.join(map(str, cells))} |" for cells in [header, ["---"] * len(header), *rows]), ""]


def _percent(value: float) -> str:
    return "unknown" if math.isnan(value) else f"{value:.0%}"


def _gb(value: float | None) -> str:
    return "unknown" if value is None or math.isnan(value) else f"{value:.1f} GB"
