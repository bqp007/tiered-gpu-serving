"""`tgs remove`: take away what still runs of a deployment whose record is deleted."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from ..connections.observer import MachineError, NotSure, Observer
from ..fleet import Copy, Fleet, RemoveRoute, Stop
from ..settings import Company, Deployment

LOOK_EVERY_S = 5


class NotRemoved(RuntimeError):
    """The message says what is left."""


def remove(
    company: Company,
    deployments: dict[str, Deployment],
    name: str,
    observer: Observer,
    confirm: Callable[[str], bool],
    say: Callable[[str], None] = print,
    wait: Callable[[float], None] = time.sleep,
) -> None:
    """The route first. Then each copy, when its answers have ended, or after the longest restart limit."""
    if name in deployments:
        raise NotRemoved(f"{name} still has a record. Delete it from deployments.yaml first")

    def look() -> tuple[Fleet, list[Copy]]:
        try:
            fleet = observer.fleet(company, deployments, datetime.now(UTC))
        except NotSure as error:
            raise NotRemoved(f"{error}. Run the command again") from error
        return fleet, [copy for copy in fleet.copies if copy.deployment == name]

    fleet, copies = look()
    places = "; ".join(f"{copy.machine} {','.join(copy.devices)}" for copy in copies)
    say(f"{name}\n  copies with devices of their own: {places or 'none'}")
    if not confirm("Take away its route, and stop these copies?"):
        raise NotRemoved("nothing changed")
    try:
        observer.act(company, RemoveRoute(name))
        for _ in range(int(company.max_restart_limit_s) // LOOK_EVERY_S):
            wait(LOOK_EVERY_S)
            fleet, copies = look()
            if all(copy.in_progress == 0 or copy.state in ("starting", "failed") for copy in copies):
                break
        for copy in copies:
            observer.act(company, Stop(name, copy.machine, copy.devices[0], "removed"))
            say(f"  stopped the copy on {copy.machine}, device {','.join(copy.devices)}")
    except MachineError as error:
        raise NotRemoved(f"{error}. Run the command again to continue") from error
    if silent := sorted(fleet.unsure | fleet.failed):
        raise NotRemoved(f"{', '.join(silent)} did not answer, and may still run a copy. Run the command again later")
    say(f"{name}: removed. Now run `tgs files` and copy the folders: this deletes its keys and its sleeping copies")
