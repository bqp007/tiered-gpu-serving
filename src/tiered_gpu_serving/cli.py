"""The `tgs` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .prometheus import PrometheusError
from .settings import SettingsError, load_company, load_deployments, load_groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tgs", description="Tiered GPU serving on Docker compose.")
    parser.add_argument("--config", type=Path, default=Path("config"), help="folder of the settings files")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("check", help="read the settings files and stop at the first error")

    report = commands.add_parser("report", help="Part 1: write the weekly report")
    report.add_argument("--out", type=Path, default=Path("out/report"))

    group = commands.add_parser("sleep-group", help="Part 2: write the files of one sleep group")
    group.add_argument("name", help="a group in groups.yaml")
    group.add_argument("--out", type=Path, default=Path("out/sleep-groups"))

    scaler = commands.add_parser("scaler", help="Part 3: run the scaler, or replay past traffic through it")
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
    if args.command == "check":
        print(f"{len(company.machines)} machines, {len(deployments)} deployments: settings are valid")
        return 0
    if args.command == "report":
        from .report import write_report

        file = args.config / "groups.yaml"
        groups = load_groups(file, company, deployments) if file.exists() else {}
        print(write_report(company, deployments, groups, args.out))
        return 0
    if args.command == "sleep-group":
        from .sleepgroup import write_group

        groups = load_groups(args.config / "groups.yaml", company, deployments)
        if args.name not in groups:
            raise SettingsError(f"groups.yaml has no group {args.name!r}; it has {sorted(groups)}")
        for path in write_group(company, deployments, groups[args.name], args.out):
            print(path)
        return 0
    from .scaler import loop, replay

    if args.action == "replay":
        return replay.main(company, deployments, args.days)
    return loop.main(args.config)


if __name__ == "__main__":
    sys.exit(main())
