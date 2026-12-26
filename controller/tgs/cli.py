"""The `tgs` command."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .commands import check, replay, report, scaler
from .commands.apply import NotApplied, apply
from .commands.files import FOLDER, write_files
from .commands.remove import NotRemoved, remove
from .connections.demand import Demand
from .connections.observer import Observer
from .connections.prometheus import PrometheusError
from .settings import Company, SettingsError, load_company, load_deployments, scaled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tgs", description="Tiered GPU serving on Docker compose.")
    parser.add_argument("--settings", type=Path, default=Path("settings"), help="folder of the settings files")
    commands = parser.add_subparsers(dest="command", required=True)

    checks = commands.add_parser("check", help="read the settings files and stop at the first error")
    checks.add_argument("--connections", action="store_true", help="also ask Prometheus, every machine and Traefik")

    reports = commands.add_parser("report", help="write the report")
    reports.add_argument("--out", type=Path, default=Path("out/report"))

    files = commands.add_parser("files", help="write the files of every machine, one folder per machine")
    files.add_argument("--out", type=Path, default=Path("out/machines"))

    one = commands.add_parser("apply", help="bring one deployment to what its record says, also in another tier")
    one.add_argument("deployment")
    one.add_argument("--yes", action="store_true", help="do not ask before the first change")

    gone = commands.add_parser("remove", help="stop all copies of a deployment whose record is deleted")
    gone.add_argument("deployment")
    gone.add_argument("--yes", action="store_true", help="do not ask first")

    scaling = commands.add_parser("scaler", help="run the scaler, or replay past traffic through it")
    scaling.add_argument("action", choices=["run", "replay"])

    for command in (reports, scaling):  # the scaler that runs follows the settings only
        command.add_argument("--days", type=int, help="of past traffic, in place of placement.history_days")

    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (SettingsError, PrometheusError, NotApplied, NotRemoved) as error:
        print(f"tgs: {error}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    company = load_company(args.settings / "company.yaml")
    deployments = load_deployments(args.settings / "deployments.yaml", company)
    if args.command == "check":
        counts = f"{len(company.machines)} machines, {len(deployments)} deployments, {len(company.sleep_groups)}"
        print(f"{counts} sleep groups: settings are valid")
        for name, d in deployments.items():
            if d.tier == "sleep_group" and len(d.sleep_groups) == 1:
                print(f"note: {name} has no second copy: after a failure it answers 503 until it has loaded from disk")
        problems = 0
        for what, problem in check.everything(company, deployments, Observer()) if args.connections else ():
            print(f"{'FAILED' if problem else 'ok':<6}  {what}{f': {problem}' if problem else ''}")
            problems += problem is not None
        return 1 if problems else 0
    if args.command == "report":
        print(report.write_report(_looking_back(company, args.days), deployments, args.out))
        return 0
    if args.command == "files":
        for path in write_files(company, deployments, args.out):
            print(path)
        print(f"Copy each folder to {FOLDER} on the machine of that name.")
        return 0
    if args.command == "apply":
        apply(company, deployments, args.deployment, Observer(), Demand(), lambda text: args.yes or _confirmed(text))
        return 0
    if args.command == "remove":
        remove(company, deployments, args.deployment, Observer(), lambda text: args.yes or _confirmed(text))
        return 0
    if args.action == "replay":
        return replay.main(_looking_back(company, args.days), scaled(deployments))
    return scaler.main(args.settings)


def _looking_back(company: Company, days: int | None) -> Company:
    days = days or company.placement.history_days
    if not days:
        raise SettingsError("placement.history_days is 0, so say with --days how far to look back")
    return replace(company, placement=replace(company.placement, history_days=days))


def _confirmed(question: str) -> bool:
    return input(f"{question} [y/N] ").strip().lower() == "y"


if __name__ == "__main__":
    sys.exit(main())
