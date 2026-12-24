"""`tgs apply`: bring one deployment to what its record says, also in another tier, while it keeps serving."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from . import check
from .copies import bounds, least_copies
from .decide import Action, Fleet, Plan, Start, Stop, plan_for
from .fleet import MachineError, NotSure, Observer
from .settings import Company, Deployment, managed

LOOK_EVERY_S = 5


class NotApplied(RuntimeError):
    """The message says what is left as it was."""


def apply(
    company: Company,
    deployments: dict[str, Deployment],
    name: str,
    observer: Observer,
    confirm: Callable[[str], bool],
    say: Callable[[str], None] = print,
    wait: Callable[[float], None] = time.sleep,
) -> None:
    if name not in managed(deployments):
        raise NotApplied(f"{name} has no `copies` in its record, so `tgs` starts and stops nothing for it")
    problems = [f"{what}: {problem}" for what, problem in check.machines(company, deployments, observer.ask) if problem]
    if problems:
        raise NotApplied("nothing changed. " + "; ".join(problems))
    started: set[tuple[str, str]] = set()
    steps = 0
    while True:
        try:
            fleet = observer.fleet(company, deployments, datetime.now(UTC))
        except NotSure as error:
            raise NotApplied(f"{error}. Run the command again to continue") from error
        plan = plan_for(company, deployments, fleet, name, busy=False)
        if not steps:
            if plan.no_room[name]:
                kind = deployments[name].device_kind
                raise NotApplied(f"no room for {plan.no_room[name]} more x {kind}. Nothing changed")
            say(_overview(deployments[name], fleet, plan))
            if plan.actions and not confirm("Go on?"):
                raise NotApplied("nothing changed")
        own = [c for c in fleet.copies if c.deployment == name]
        did_not_start = started & {(c.machine, c.devices[0]) for c in own if c.state == "failed"}
        for action in plan.actions:
            say(f"  {_words(action)}")
            try:
                log = observer.act(company, action)
            except MachineError as error:
                raise NotApplied(f"{error}. Every copy in the route still serves") from error
            if isinstance(action, Start):
                started.add((action.machine, action.devices[0]))
            if isinstance(action, Stop) and (action.machine, action.device) in did_not_start:
                outcome = f"the new copy on {action.machine} did not get ready. The others still serve"
                raise NotApplied(f"{outcome}. Its last log lines:\n{log}")
        steps += 1
        starting = any(c.state == "starting" for c in own)
        draining = any(c.in_progress and not _listed(c.url, name, fleet) for c in own)
        if not plan.actions and not starting and not draining:
            if plan.no_room[name]:
                raise NotApplied(f"no room to replace the last copies of {name}. They still serve")
            if deployments[name].tier == "sleep_group" and name not in fleet.sleeping:
                left = "Its last copy of its own still serves" if own else "It has no other copy"
                raise NotApplied(f"no sleeping copy of {name} can answer yet. {left}")
            if None in fleet.routes:
                raise NotApplied("a router does not answer, so the old copies stay. Run the command again to continue")
            say(f"{name}: done")
            return
        wait(LOOK_EVERY_S)


def _listed(url: str, name: str, fleet: Fleet) -> bool:
    return any(url in routes[name].urls for routes in fleet.routes if routes and name in routes)


def _overview(d: Deployment, fleet: Fleet, plan: Plan) -> str:
    copies = [f"{c.machine} {','.join(c.devices)}" for c in fleet.copies if c.deployment == d.name]
    limits = bounds(d, least_copies(d), busy=False)
    after = "none, it sleeps" if limits.ceiling == 0 else f"{limits.floor} on {d.device_kind}"
    return (
        f"{d.name}, tier {d.tier}\n"
        f"  copies of its own now:   {'; '.join(copies) or 'none'}\n"
        f"  copies of its own after: {after}\n"
        f"  sleeps in:               {', '.join(d.sleep_groups) or 'no sleep group'}"
        + ("" if plan.actions else "\n  nothing to do")
    )


def _words(action: Action) -> str:
    if isinstance(action, Start):
        return f"start a copy on {action.machine}, device {','.join(action.devices)}"
    if isinstance(action, Stop):
        return f"stop the copy on {action.machine}, device {action.device}: {action.reason}"
    return f"route: {', '.join(action.urls) if action.urls else 'its sleeping copies only'}"
