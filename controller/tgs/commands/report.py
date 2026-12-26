"""The report. It measures and suggests; it changes nothing, and no other module needs it."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..connections import prometheus
from ..decisions.copies import copies_for, least_copies, long_wait_s, planned_copies
from ..decisions.tiers import Suggestion, suggest_tier
from ..decisions.traffic import MINUTES_A_DAY, Traffic, active_minutes
from ..settings import Company, Deployment, members_of, room_gb

TIER_NAMES = {None: "not managed", "dedicated": "Dedicated", "warm_slice": "Warm slice", "sleep_group": "Sleep group"}
HARDLY_USED = 0.1  # of a GPU, or of the copies of a deployment


@dataclass(frozen=True)
class Gpu:
    machine: str
    number: int
    utilization: float  # 0 to 1; nan: unknown
    memory_gb: float


@dataclass(frozen=True)
class Use:
    """What a deployment holds, and what its traffic makes of it. nan: unknown."""

    deployment: Deployment
    traffic: Traffic
    copies: float  # with devices of their own, on average
    gpus: float  # that these copies hold: a slice is a part of one
    used: float  # 0 to 1: the average traffic, in the copies' worth that the record states, of the copies held
    full_minutes: float  # in which requests waited inside the copies: one serves less than its record says

    @property
    def unused_gpus(self) -> float:
        return self.gpus * (1 - self.used)


@dataclass(frozen=True)
class Move:
    deployment: Deployment
    suggestion: Suggestion
    held_gb: float  # by all copies today; nan: unknown
    peak_copies: int | None  # None: a field of the record, or the traffic, is missing
    freed_gb: float
    freed_gpus: float  # whole ones: not on a GPU that others share


@dataclass(frozen=True)
class Report:
    now: datetime
    days: int
    gpus: list[Gpu]
    uses: list[Use]  # those with the most unused GPUs first
    moves: list[Move]
    crowded_minutes: dict[str, tuple[int, int]]  # per sleep group: normally, and with the worst other machine lost


def write_report(company: Company, deployments: dict[str, Deployment], out: Path) -> Path:
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    traffic = prometheus.traffic(company, deployments, now - timedelta(company.placement.history_days), now)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.md"
    copies = prometheus.average_copies(company, deployments)
    path.write_text(render(build_report(company, deployments, traffic, copies, read_gpus(company), now)))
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
    traffic: dict[str, Traffic],
    copies: Mapping[str, float],
    gpus: list[Gpu],
    now: datetime,
) -> Report:
    uses = [_use(company, d, traffic[name], copies.get(name, math.nan)) for name, d in deployments.items()]
    uses.sort(key=lambda u: (-_known(u.unused_gpus), u.deployment.name))
    moves = [_move(company, use) for use in uses]
    moves.sort(key=lambda m: (-_known(m.freed_gb), m.deployment.name))
    return Report(
        now=now,
        days=company.placement.history_days,
        gpus=gpus,
        uses=uses,
        moves=moves,
        crowded_minutes={name: _crowded_minutes(company, deployments, name, traffic) for name in company.sleep_groups},
    )


def _use(company: Company, d: Deployment, traffic: Traffic, copies: float) -> Use:
    used = math.nan
    if d.average_rps and traffic.known_minutes and copies > 0:
        used = min(1.0, traffic.average_rps / d.average_rps / copies)
    gpus = copies * _copy_gb(company, d) / company.gpu_types[d.gpu_type].memory_gb
    full_minutes = math.nan
    if traffic.peak_rps == 0 or not all(map(math.isnan, traffic.wait_s)):  # without a request, nothing waited
        full_minutes = sum(wait > long_wait_s(company, d) for wait in traffic.wait_s)
    return Use(d, traffic, copies, gpus, used, full_minutes)


def _copy_gb(company: Company, d: Deployment) -> float:
    """GPU memory that nobody else can use: the whole devices of a copy. Only for copies that a team starts itself, a
    measured value counts."""
    gpu = company.gpu_types[d.gpu_type]
    if d.gpu_memory_gb is not None and d.copies is None:
        return d.gpu_memory_gb
    if d.tier == "warm_slice":
        return next(s.memory_gb for s in gpu.slices if s.profile == d.slice)
    return d.gpus_per_copy * gpu.memory_gb


def _move(company: Company, use: Use) -> Move:
    d, load = use.deployment, company.scaler.add_at_load
    suggestion = suggest_tier(d, use.traffic, company.gpu_types[d.gpu_type], company.placement, load)
    peak_copies = None
    if d.average_rps and use.traffic.known_minutes:
        peak_copies = max(least_copies(d), copies_for(use.traffic.peak_rps / d.average_rps, load))
    held, kept = use.copies * _copy_gb(company, d), math.nan
    if suggestion.tier == "dedicated" or suggestion.tier == d.tier == "sleep_group":
        kept = held
    elif suggestion.tier == "sleep_group":
        kept = 2 * company.placement.sleeping_memory_gb  # its main and its second copy
    elif suggestion.slice is not None and peak_copies is not None:
        kept = peak_copies * suggestion.slice.memory_gb
    freed_gb = max(held - kept, 0.0)  # nan stays: 0 is not above it
    freed_gpus = freed_gb  # 0, or not known
    if _copy_gb(company, d) < d.gpus_per_copy * company.gpu_types[d.gpu_type].memory_gb:
        freed_gpus = 0.0  # it has no whole GPU, so this is known without a suggestion too
    elif freed_gb > 0:
        freed_gpus = use.copies * d.gpus_per_copy
    return Move(d, suggestion, held, peak_copies, freed_gb, freed_gpus)


def _known(value: float) -> float:
    return 0.0 if math.isnan(value) else value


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
    no_data = [use.deployment.name for use in report.uses if not use.traffic.known_minutes]
    lines = [
        f"# GPU report: {report.now.date()}",
        "",
        f"- Days of history: {report.days}. No data: {', '.join(no_data) or 'none'}",
        f"- GPUs: {len(report.gpus)}, average utilization {_percent(average)}, "
        f"{sum(v < HARDLY_USED for v in known)} under {_percent(HARDLY_USED)}, {known.count(0)} at 0% in every sample",
        *_table(
            ["Machine", "GPU", "Utilization", "Memory used"],
            [[g.machine, g.number, _percent(g.utilization), _gb(g.memory_gb)] for g in report.gpus],
        ),
        "## GPUs by team",
        *_table(
            ["Team", "GPUs held", "Unused", f"Under {_percent(HARDLY_USED)} used", "Of these, may share a GPU"],
            _team_rows(report.uses),
        ),
        "Unused is what the average traffic leaves free on the GPUs that the copies hold.",
        "",
        "## The plan and the traffic",
        *_table(
            ["Deployment", "Team", "Days measured", "Copies planned", "Copies held", "GPUs held", "Used",
             "Average RPS planned", "Average RPS", "Peak RPS planned", "Peak RPS", "Minutes with full copies",
             "May share"],
            [_use_row(use) for use in report.uses],
        ),
        "In a minute with full copies, requests waited inside them. Many such minutes below the planned peak: one copy "
        "serves less than its record says, and needs a larger device.",
        "",
        "## Suggested moves",
        *_table(
            ["Deployment", "Team", "Tier", "Suggested", "Copies for the peak", "Memory held", "Frees",
             "Whole GPUs freed", "Answer"],
            [_move_row(move) for move in report.moves],
        ),
        f"Whole GPUs freed by all moves together: {_freed_gpus(report.moves)}. New sleep groups need at least two, and "
        "slices need some. A GPU that several deployments share does not count, even when all of them leave it.",
        "",
        "The copies for the peak assume that a copy on a slice serves the planned average too. Its team confirms that.",
        "",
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


def _team_rows(uses: list[Use]) -> list[list[object]]:
    teams: dict[str, list[Use]] = defaultdict(list)
    for use in uses:
        teams[use.deployment.team].append(use)
    rows = []
    for team, own in sorted(teams.items(), key=lambda item: -sum(_known(use.unused_gpus) for use in item[1])):
        hardly_used = [use.deployment for use in own if use.used < HARDLY_USED]
        rows.append([
            team, _total(use.gpus for use in own), _total(use.unused_gpus for use in own),
            ", ".join(d.name for d in hardly_used), ", ".join(d.name for d in hardly_used if d.may_share),
        ])  # fmt: skip
    return rows


def _use_row(use: Use) -> list[object]:
    d, traffic = use.deployment, use.traffic
    planned = d.peak_to_average is not None
    peak = d.average_rps * d.peak_to_average if planned and d.average_rps else math.nan
    return [
        d.name, d.team, _number(traffic.known_minutes / MINUTES_A_DAY, 1), planned_copies(d) if planned else "unknown",
        _number(use.copies, 1), _number(use.gpus, 1), _percent(use.used), _number(d.average_rps),
        _number(traffic.average_rps), _number(peak), _number(traffic.peak_rps), _number(use.full_minutes, 0),
        "yes" if d.may_share else "no",
    ]  # fmt: skip


def _freed_gpus(moves: list[Move]) -> str:
    """By type, because a team that needs one type cannot use the other."""
    freed: dict[str, list[float]] = defaultdict(list)
    for move in moves:
        freed[move.deployment.gpu_type].append(move.freed_gpus)
    return ", ".join(f"{gpu_type} {_total(gpus)}" for gpu_type, gpus in sorted(freed.items()))


def _move_row(move: Move) -> list[object]:
    d, tier = move.deployment, move.suggestion.tier
    return [
        d.name, d.team, TIER_NAMES[d.tier], "unknown" if tier is None else TIER_NAMES[tier],
        "unknown" if move.peak_copies is None else move.peak_copies, _gb(move.held_gb), _gb(move.freed_gb),
        _number(move.freed_gpus, 1),
        "accept / decline" if tier not in (None, d.tier) else "",
    ]  # fmt: skip


def _table(header: list[str], rows: Iterable[Iterable[object]]) -> list[str]:
    return ["", *(f"| {' | '.join(map(str, cells))} |" for cells in [header, ["---"] * len(header), *rows]), ""]


def _percent(value: float) -> str:
    return "unknown" if math.isnan(value) else f"{value:.0%}"


def _number(value: float | None, digits: int = 2) -> str:
    return "unknown" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _total(values: Iterable[float]) -> str:
    """Of numbers from 0 up. It says when some of them are not known."""
    values = list(values)
    known = [value for value in values if not math.isnan(value)]
    if not known:
        return "unknown"
    return f"{'' if len(known) == len(values) else 'at least '}{sum(known):.1f}"


def _gb(value: float) -> str:
    return "unknown" if math.isnan(value) else f"{value:.1f} GB"
