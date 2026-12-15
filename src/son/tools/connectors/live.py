"""Live per-session operation registry tracking deadlines, skips, and retries."""

from __future__ import annotations

import threading
import time

from son.tools.connectors.contract import Actor, SettleReason, TargetState
from son.tools.connectors.operation import ConnectionOperation


class LiveOperationRegistry:
    """Holds open ConnectionOperation instances keyed by session_id."""

    def __init__(self) -> None:
        self._ops: dict[str, ConnectionOperation] = {}
        self._lock = threading.Lock()

    def register(self, op: ConnectionOperation) -> None:
        with self._lock:
            self._ops[op.session_id] = op

    def get(self, session_id: str) -> ConnectionOperation | None:
        with self._lock:
            return self._ops.get(session_id)

    def check_deadlines(self, *, now: float | None = None) -> list[str]:
        ts = time.monotonic() if now is None else now
        expired_sessions: list[str] = []
        with self._lock:
            for sid, op in list(self._ops.items()):
                if op.settled:
                    continue
                if (ts - op.created_at) >= op.deadline_seconds:
                    for rec in op.targets.values():
                        if rec.state == TargetState.initiated:
                            op.transition(rec.slug, TargetState.expired, actor=Actor.clock, reason="deadline")
                    op.settle(SettleReason.deadline)
                    expired_sessions.append(sid)
        return expired_sessions

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._ops.pop(session_id, None)
