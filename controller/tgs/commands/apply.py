"""`tgs apply`: bring one deployment to what its record says, also in another tier, while it keeps serving."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime

from ..connections.demand import Demand
from ..connections.observer import MachineError, NotSure, Observer
from ..decisions.copies import Need
from ..decisions.decide import Plan, plan_for
from ..fleet import Action, Fleet, Start, Stop
from ..settings import Company, Deployment, managed
from . import check
from .files import machine_settings

LOOK_EVERY_S = 5
TRIES = 12  # of a step that changes nothing: a minute


class NotApplied(RuntimeError):
    """The message says what is left as it was."""


def apply(
    company: Company,
    deployments: dict[str, Deployment],
    name: str,
    observer: Observer,
    demand: Demand,
    confirm: Callable[[str], bool],
    say: Callable[[str], None] = print,
    wait: Callable[[float], None] = time.sleep,
) -> None:
    if name not in deployments:
        raise NotApplied(f"no record has the name {name}")
    if name not in managed(deployments):
        raise NotApplied(f"{name} has no `copies` in its record, so `tgs` starts and stops nothing for it")
    if problems := _old_files(company, deployments, name, observer):
        raise NotApplied("nothing changed. " + "; ".join(problems))

    machines: set[str] = set()  # where this command saw a copy of the deployment

    def look() -> tuple[Fleet, Plan, int, str | None]:
        """What runs and the next steps. Then the copies that find no room, and why Prometheus does not answer."""
        now = datetime.now(UTC)
        try:
            fleet = observer.fleet(company, deployments, now)
        except NotSure as error:
            raise NotApplied(f"{error}. Run the command again to continue") from error
        needs, unmeasured = demand.needs(company, deployments, now)
        plan = _plan(company, deployments, needs, fleet, name, machines)
        # In a sleep group, no copy of its own is a must: the sleeping ones answer.
        return fleet, plan, 0 if deployments[name].tier == "sleep_group" else plan.no_room[name], unmeasured

    fleet, plan, no_room, unmeasured = look()
    if None in fleet.routes:
        routers = [
            i.address for i, routes in zip(company.router.instances, fleet.routes, strict=True) if routes is None
        ]
        raise NotApplied(f"nothing changed. Traefik's API does not answer on {', '.join(routers)}")
    if no_room:
        problem = f"no room for {no_room} more x {deployments[name].device_kind}. Nothing changed"
        if unmeasured:
            problem += f". Without metrics, no spare copy of another deployment can leave: {unmeasured}"
        if silent := sorted(fleet.unsure | fleet.failed):
            problem += f". These machines do not answer: {', '.join(silent)}"
        raise NotApplied(problem)
    say(_overview(deployments[name], fleet, plan))
    if (plan.actions or name in plan.waits_for) and not confirm("Go on?"):
        raise NotApplied("nothing changed")

    started: set[tuple[str, str]] = set()
    before, looks = None, 0
    while plan.actions or name in plan.waits_for:
        # Every look at the same state counts. Something has to change in time, else a person has to look.
        state = [*map(_words, plan.actions)], plan.waits_for.get(name)
        looks = looks + 1 if state == before else 1
        if looks > _patience(company, plan):
            raise NotApplied(_no_progress(plan, name))
        if state != before:
            for line in state[0] or [f"wait: {plan.waits_for[name]}"]:
                say(f"  {line}")
        refused = _act(company, plan, fleet, name, observer, started)
        before = state
        wait(LOOK_EVERY_S)
        fleet, plan, no_room, _ = look()
        if refused and refused[0] in map(_words, plan.actions):  # else the scaler did the same step a moment before
            raise NotApplied(f"{refused[1]}. Every copy in the route still serves")
    if no_room:
        raise NotApplied(f"no room to replace the last copies of {name}. They still serve")
    say(f"{name}: done")


def _old_files(company: Company, deployments: dict[str, Deployment], name: str, observer: Observer) -> list[str]:
    """What keeps the first step from being safe. A lost GPU machine does not: the others can still change."""
    routers = {instance.address for instance in company.router.instances}
    problems = []
    for address, settings in machine_settings(company, deployments).items():
        if address not in routers and name not in settings["compose_files"]:
            continue
        try:
            problem = check.files_on(company, deployments, address, settings, observer.ask)
        except MachineError as error:
            problem = str(error) if address in routers else None
        if problem:
            problems.append(f"{address}: {problem}")
    return problems


def _plan(
    company: Company,
    deployments: dict[str, Deployment],
    needs: dict[str, Need],
    fleet: Fleet,
    name: str,
    machines: set[str],
) -> Plan:
    """`machines` grows here. While one of them does not answer, a copy may still run there, also after it left the
    route."""
    plan = plan_for(company, deployments, needs, fleet, name)
    machines |= {copy.machine for copy in fleet.copies if copy.deployment == name}
    if name not in plan.waits_for and (silent := machines & fleet.unsure):
        plan = replace(plan, waits_for={name: f"{', '.join(sorted(silent))} does not answer"})
    return plan


def _act(
    company: Company, plan: Plan, fleet: Fleet, name: str, observer: Observer, started: set[tuple[str, str]]
) -> tuple[str, MachineError] | None:
    """Take the steps up to the first that is refused, and return that one, in words, with the reason.

    `started`: machine and first device of the copies that this command started; it grows here.
    """
    failed = {(c.machine, c.devices[0]) for c in fleet.copies if c.deployment == name and c.state == "failed"}
    for action in plan.actions:
        try:
            log = observer.act(company, action)
        except MachineError as error:
            return _words(action), error
        if isinstance(action, Start):
            started.add((action.machine, action.devices[0]))
        if isinstance(action, Stop) and (action.machine, action.device) in started & failed:
            outcome = f"the new copy on {action.machine} did not get ready. The others still serve"
            raise NotApplied(f"{outcome}. Its last log lines:\n{log}")
    return None


def _patience(company: Company, plan: Plan) -> int:
    """Looks at the same state: a step takes effect at once, a copy may need all the time that it has to start."""
    if plan.actions:
        return TRIES
    rule = company.scaler
    return (rule.start_timeout_minutes + rule.failed_after_minutes) * 60 // LOOK_EVERY_S


def _no_progress(plan: Plan, name: str) -> str:
    if plan.actions:
        problem = f"no effect after {TRIES} tries: {'; '.join(map(_words, plan.actions))}"
    else:
        problem = plan.waits_for[name]
    return f"{problem}. Every copy in the route still serves. Run the command again to continue"


def _overview(d: Deployment, fleet: Fleet, plan: Plan) -> str:
    copies = [f"{c.machine} {','.join(c.devices)}" for c in fleet.copies if c.deployment == d.name]
    after = "none, it sleeps"
    if plan.wanted[d.name]:
        after = f"{plan.wanted[d.name]} on {d.device_kind}"
        if d.tier == "sleep_group":
            after += ", while it is new or was lately too busy to share"
    return (
        f"{d.name}, tier {d.tier}\n"
        f"  copies of its own now:   {'; '.join(copies) or 'none'}\n"
        f"  copies of its own after: {after}\n"
        f"  sleeps in:               {', '.join(d.sleep_groups) or 'no sleep group'}"
        + ("" if plan.actions or d.name in plan.waits_for else "\n  nothing to do")
    )


def _words(action: Action) -> str:
    if isinstance(action, Start):
        return f"start a copy on {action.machine}, device {','.join(action.devices)}"
    if isinstance(action, Stop):
        return f"stop the copy of {action.deployment} on {action.machine}, device {action.device}: {action.reason}"
    return f"route of {action.deployment}: {', '.join(action.urls) or 'no copy of its own'}"
