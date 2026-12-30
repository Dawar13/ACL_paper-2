"""Shared small helpers for the study package (lead-owned)."""
from __future__ import annotations


class TimeUp(Exception):
    """Raised by a long loop when the VM's minutes run out; the controller records 'not run: time'."""


class HardStop(Exception):
    """Non-finite loss or solver failure: the only hard stops (instruction 'Status and limits')."""


def check_time(S, need: float = 2.0, what: str = "") -> None:
    if S.get("left") is not None and S["left"]() < need:
        raise TimeUp(what or "time cap")
