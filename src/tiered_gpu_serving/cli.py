"""The `tgs` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import connections, report
from .prometheus import PrometheusError
from .scaler import loop, replay
from .settings import SettingsError, load_company, load_deployments, load_groups, scaled
from .sleepgroup import write_group


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tgs", description="Tiered GPU serving on Docker compose.")
    parser.add_argument("--config", type=Path, default=Path("config"), help="folder of the settings files")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="read the settings files and stop at the first error")
    check.add_argument("--connections", action="store_true", help="also try Prometheus, tgs-machine and Traefik")

    weekly = commands.add_parser("report", help="write the weekly report")
    weekly.add_argument("--out", type=Path, default=Path("out/report"))

    group = commands.add_parser("sleep-group", help="write the files of one sleep group")
    group.add_argument("name", help="a group in groups.yaml")
    group.add_argument("--out", type=Path, default=Path("out/sleep-groups"))

    scaler = commands.add_parser("scaler", help="run the scaler, or replay past traffic through it")
    scaler.add_argument("action", choices=["run", "replay"])
    scaler.add_argument("--days", type=int, default=7, help="replay: days of history")

    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (SettingsError, PrometheusError) as error:
        print(f"tgs: {error}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    company = load_company(args.config / "company.yaml")
    deployments = load_deployments(args.config / "deployments.yaml", company)
    file = args.config / "groups.yaml"
    groups = load_groups(file, company, deployments) if file.exists() else {}
    if args.command == "check":
        found = f"{len(company.machines)} machines, {len(deployments)} deployments, {len(groups)} sleep groups"
        print(f"{found}: settings are valid")
        problems = 0
        for checked, problem in connections.check(company, deployments) if args.connections else ():
            print(f"{'FAILED' if problem else 'ok':<6}  {checked}{f': {problem}' if problem else ''}")
            problems += problem is not None
        return 1 if problems else 0
    if args.command == "report":
        print(report.write_report(company, deployments, groups, args.out))
        return 0
    if args.command == "sleep-group":
        if args.name not in groups:
            raise SettingsError(f"groups.yaml has no group {args.name!r}; it has {sorted(groups)}")
        for path in write_group(company, deployments, groups[args.name], args.out):
            print(path)
        return 0
    if args.action == "replay":
        return replay.main(company, scaled(deployments), args.days)
    return loop.main(args.config)


if __name__ == "__main__":
    sys.exit(main())
