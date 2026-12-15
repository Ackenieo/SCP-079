"""Connector lifecycle state-machine contract: states, actors, and valid transitions."""

from __future__ import annotations

from enum import Enum
from typing import Optional


class TargetState(str, Enum):
    pending = "pending"
    initiated = "initiated"
    connected = "connected"
    skipped = "skipped"
    failed = "failed"
    expired = "expired"
    not_connected = "not_connected"


class Actor(str, Enum):
    user = "user"
    backend_watcher = "backend_watcher"
    clock = "clock"


class SettleReason(str, Enum):
    all_resolved = "all_resolved"
    continue_ = "continue"
    deadline = "deadline"
    interrupt = "interrupt"


KINDS: tuple[str, ...] = ("connector", "mcp", "plugin", "skill")

RESOLVED_STATES = frozenset({TargetState.connected, TargetState.skipped})
_RESOLVED_BY_KIND = {kind: RESOLVED_STATES | {TargetState.failed} for kind in ("plugin", "skill")}


def resolves(kind: str, state: TargetState) -> bool:
    return state in _RESOLVED_BY_KIND.get(kind, RESOLVED_STATES)


_S, _A = TargetState, Actor

TRANSITIONS: dict[tuple[str, TargetState], dict[TargetState, Actor]] = {
    ("connector", _S.pending): {
        _S.initiated: _A.backend_watcher,
        _S.failed: _A.backend_watcher,
        _S.skipped: _A.user,
    },
    ("connector", _S.initiated): {
        _S.connected: _A.backend_watcher,
        _S.failed: _A.backend_watcher,
        _S.expired: _A.clock,
        _S.skipped: _A.user,
    },
    ("connector", _S.failed): {
        _S.initiated: _A.user,
        _S.skipped: _A.user,
    },
    ("connector", _S.expired): {
        _S.initiated: _A.user,
        _S.skipped: _A.user,
    },
    ("mcp", _S.pending): {
        _S.initiated: _A.backend_watcher,
        _S.failed: _A.backend_watcher,
        _S.skipped: _A.user,
    },
    ("mcp", _S.initiated): {
        _S.connected: _A.backend_watcher,
        _S.failed: _A.backend_watcher,
        _S.skipped: _A.user,
    },
    ("mcp", _S.failed): {
        _S.initiated: _A.user,
        _S.skipped: _A.user,
    },
}

for _kind in ("plugin", "skill"):
    for (_k, _from), _edges in list(TRANSITIONS.items()):
        if _k == "mcp":
            TRANSITIONS[(_kind, _from)] = dict(_edges)


def allowed(kind: str, current: TargetState, to: TargetState) -> Optional[Actor]:
    """Return the sole Actor permitted to move *(kind, current)* -> *to*, or None."""
    return TRANSITIONS.get((kind, current), {}).get(to)
