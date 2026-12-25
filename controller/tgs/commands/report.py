"""The report. It measures and suggests; it changes nothing, and no other module needs it."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..connections import prometheus
from ..decisions.copies import copies_for, least_copies
from ..decisions.tiers import Suggestion, suggest_tier
from ..decisions.traffic import MINUTES_A_DAY, Traffic, active_minutes
from ..settings import Company, Deployment, members_of, room_gb

TIER_NAMES = {None: "not managed", "dedicated": "Dedicated", "warm_slice": "Warm slice", "sleep_group": "Sleep group"}
HARDLY_USED = 0.1  # utilization of a GPU


@dataclass(frozen=True)
class Gpu:
    machine: str
    number: int
    utilization: float  # 0 to 1; nan: unknown
    memory_gb: float


@dataclass(frozen=True)
class Move:
    deployment: Deployment
    traffic: Traffic
    suggestion: Suggestion
    held_gb: float | None  # by all copies today; None: a field of the record is missing
    peak_copies: int | None
    freed_gb: float | None


@dataclass(frozen=True)
class Report:
    now: datetime
    days_asked: int
    minutes_found: int
    gpus: list[Gpu]
    moves: list[Move]
    crowded_minutes: dict[str, tuple[int, int]]  # per sleep group: normally, and with the worst other machine lost


def write_report(company: Company, deployments: dict[str, Deployment], out: Path) -> Path:
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    traffic = prometheus.traffic(company, deployments, now - timedelta(company.placement.history_days), now)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    path.write_text(render(build_report(company, deployments, traffic, read_gpus(company), now)))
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
    company: Company, deployments: dict[str, Deployment], traffic: dict[str, Traffic], gpus: list[Gpu], now: datetime
) -> Report:
    moves = [_move(company, d, traffic[name]) for name, d in deployments.items()]
    moves.sort(key=lambda m: (-(m.freed_gb or 0), m.deployment.name))
    days = company.placement.history_days
    return Report(
        now=now,
        days_asked=days,
        # A suggestion is as good as the history behind it.
        minutes_found=min([days * MINUTES_A_DAY, *(traffic[name].known_minutes for name in deployments)]),
        gpus=gpus,
        moves=moves,
        crowded_minutes={name: _crowded_minutes(company, deployments, name, traffic) for name in company.sleep_groups},
    )


def _move(company: Company, d: Deployment, traffic: Traffic) -> Move:
    load = company.scaler.add_at_load
    suggestion = suggest_tier(d, traffic, company.gpu_types[d.gpu_type], company.placement, load)
    peak_copies = None
    if d.capacity is not None:
        highest = max((v for v in traffic.demands(d.capacity) if not math.isnan(v)), default=0.0)
        peak_copies = max(least_copies(d), copies_for(highest, load))
    held = None if d.gpu_memory_gb is None else len(d.placed_on) * d.gpu_memory_gb
    kept = None
    if suggestion.tier == "dedicated":
        kept = held
    elif suggestion.tier == "sleep_group":
        kept = 2 * company.placement.sleeping_memory_gb  # its main and its second copy
    elif suggestion.slice is not None and peak_copies is not None:
        kept = peak_copies * suggestion.slice.memory_gb
    freed = None if held is None or kept is None else max(0.0, held - kept)
    return Move(d, traffic, suggestion, held, peak_copies, freed)


def _crowded_minutes(
    company: Company, deployments: dict[str, Deployment], group: str, traffic: dict[str, Traffic]
) -> tuple[int, int]:
    """Minutes in which the active members did not fit awake together: with their main copies at work, and with the
    second copies that answer when one other machine is lost."""

    def crowded(members: list[Deployment]) -> int:
        idle_after = company.placement.idle_after_minutes
        awake_gb = [[d.awake_memory_gb * a for a in active_minutes(traffic[d.name], idle_after)] for d in members]
        return sum(sum(minute) > room for minute in zip(*awake_gb, strict=True))

    room, members = room_gb(company, group, deployments), members_of(group, deployments)
    mains = [d for d in members if d.sleep_groups[0] == group]
    seconds: dict[str, list[Deployment]] = {}  # by the machine that has their main copies
    for d in members:
        if d not in mains:
            seconds.setdefault(company.sleep_groups[d.sleep_groups[0]].machine, []).append(d)
    normal = crowded(mains)
    return normal, max([normal, *(crowded(mains + others) for others in seconds.values())])


# --- Markdown ---------------------------------------------------------------


def render(report: Report) -> str:
    known = [g.utilization for g in report.gpus if not math.isnan(g.utilization)]
    average = sum(known) / len(known) if known else math.nan
    days = report.minutes_found / MINUTES_A_DAY
    lines = [
        f"# GPU report: {report.now.date()}",
        "",
        f"- History: {days:.1f} of {report.days_asked} days{'' if days >= report.days_asked else ' (provisional)'}",
        f"- GPUs: {len(report.gpus)}, average utilization {_percent(average)}, "
        f"{sum(v < HARDLY_USED for v in known)} under {_percent(HARDLY_USED)}",
        *_table(
            ["Machine", "GPU", "Utilization", "Memory used"],
            [[g.machine, g.number, _percent(g.utilization), _gb(g.memory_gb)] for g in report.gpus],
        ),
        "## Suggested moves",
        *_table(
            ["Deployment", "Team", "Average RPS", "Peak RPS", "Peak over forecast", "Copies today",
             "Copies for the peak", "Memory held", "Tier", "Suggested", "Frees", "Answer"],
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
    lines.append("")
    if report.crowded_minutes:
        lines += [
            "## Sleep groups",
            *_table(
                ["Group", "Minutes without room for all", "With one other machine lost"],
                [[name, *minutes] for name, minutes in report.crowded_minutes.items()],
            ),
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
        "unknown" if move.peak_copies is None else move.peak_copies, _gb(move.held_gb), TIER_NAMES[d.tier],
        "unknown" if tier is None else TIER_NAMES[tier], _gb(move.freed_gb),
        "accept / decline" if tier not in (None, d.tier) else "",
    ]  # fmt: skip


def _table(header: list[str], rows: Iterable[Iterable[object]]) -> list[str]:
    return ["", *(f"| {' | '.join(map(str, cells))} |" for cells in [header, ["---"] * len(header), *rows]), ""]


def _percent(value: float) -> str:
    return "unknown" if math.isnan(value) else f"{value:.0%}"


def _gb(value: float | None) -> str:
    return "unknown" if value is None or math.isnan(value) else f"{value:.1f} GB"
