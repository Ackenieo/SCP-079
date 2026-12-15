"""Local MCP connector lifecycle actions (enable / authorize)."""

from __future__ import annotations

from typing import Any, Callable

from son.tools.connectors.contract import Actor, SettleReason, TargetState
from son.tools.connectors.operation import ConnectionOperation, TargetRecord


def run_mcp_operation(
    mcp_targets: list[dict[str, Any]],
    action: str,
    *,
    session_id: str = "default",
    mcp_backend: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    records = [TargetRecord(slug=t["slug"], kind="mcp") for t in mcp_targets]
    op = ConnectionOperation.create(session_id=session_id, action=action, records=records)

    for t in mcp_targets:
        slug = t["slug"]
        op.transition(slug, TargetState.initiated, actor=Actor.backend_watcher)
        if mcp_backend is not None:
            res = mcp_backend(slug, action)
            if res.get("connected") or res.get("success"):
                op.transition(
                    slug,
                    TargetState.connected,
                    actor=Actor.backend_watcher,
                    tools=tuple(res.get("tools") or ()),
                )
            elif res.get("connect_url"):
                op.targets[slug].connect_url = str(res["connect_url"])
            else:
                op.transition(
                    slug,
                    TargetState.failed,
                    actor=Actor.backend_watcher,
                    reason=str(res.get("error") or "MCP operation failed"),
                )
        else:
            op.transition(
                slug,
                TargetState.connected if action == "enable" else TargetState.failed,
                actor=Actor.backend_watcher,
                reason="" if action == "enable" else "No MCP OAuth backend attached",
            )

    if op.is_all_resolved():
        return {"success": True, **op.settle(SettleReason.all_resolved)}
    return {"success": True, **op.settle(SettleReason.continue_)}
