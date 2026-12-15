"""Stateful ConnectionOperation enforcing contract transitions and settlement."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from son.tools.connectors.contract import (
    Actor,
    SettleReason,
    TargetState,
    allowed,
    resolves,
)


@dataclass
class TargetRecord:
    slug: str
    kind: str
    state: TargetState = TargetState.pending
    connect_url: str = ""
    account_alias: str = ""
    reason: str = ""
    tools: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "kind": self.kind,
            "state": self.state.value,
            "connect_url": self.connect_url,
            "account_alias": self.account_alias,
            "reason": self.reason,
            "tools": list(self.tools),
        }


@dataclass
class ConnectionOperation:
    op_id: str
    session_id: str
    action: str
    targets: dict[str, TargetRecord] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)
    deadline_seconds: float = 300.0
    settled: bool = False
    settle_reason: SettleReason | None = None

    @classmethod
    def create(
        cls,
        *,
        session_id: str,
        action: str,
        records: list[TargetRecord],
        deadline_seconds: float = 300.0,
    ) -> ConnectionOperation:
        return cls(
            op_id=f"op_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            action=action,
            targets={r.slug: r for r in records},
            deadline_seconds=deadline_seconds,
        )

    def transition(
        self,
        slug: str,
        to_state: TargetState,
        *,
        actor: Actor,
        reason: str = "",
        connect_url: str = "",
        tools: tuple[str, ...] = (),
    ) -> TargetRecord:
        if self.settled:
            raise RuntimeError(f"Operation {self.op_id} is already settled")
        rec = self.targets.get(slug)
        if rec is None:
            raise KeyError(f"Unknown target slug in operation {self.op_id}: {slug}")
        required_actor = allowed(rec.kind, rec.state, to_state)
        if required_actor is None:
            raise ValueError(
                f"Illegal transition ({rec.kind}): {rec.state.value} -> {to_state.value}"
            )
        if required_actor != actor:
            raise PermissionError(
                f"Actor {actor.value!r} cannot perform {rec.state.value} -> {to_state.value}; "
                f"requires {required_actor.value!r}"
            )
        rec.state = to_state
        if reason:
            rec.reason = reason
        if connect_url:
            rec.connect_url = connect_url
        if tools:
            rec.tools = tuple(tools)
        return rec

    def is_all_resolved(self) -> bool:
        return all(resolves(r.kind, r.state) for r in self.targets.values())

    def settle(self, reason: SettleReason) -> dict[str, Any]:
        if not self.settled:
            for rec in self.targets.values():
                if not resolves(rec.kind, rec.state):
                    rec.state = TargetState.not_connected
            self.settled = True
            self.settle_reason = reason
        return {
            "op_id": self.op_id,
            "session_id": self.session_id,
            "action": self.action,
            "settled": True,
            "settle_reason": (self.settle_reason or reason).value,
            "targets": [r.to_dict() for r in self.targets.values()],
        }
