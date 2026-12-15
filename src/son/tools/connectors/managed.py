"""Hosted connector actions (status, display, connect, reconnect, rename)."""

from __future__ import annotations

from typing import Any

from son.tools.connectors.contract import Actor, SettleReason, TargetState
from son.tools.connectors.gateway.client import ConnectorGatewayClient
from son.tools.connectors.live import LiveOperationRegistry
from son.tools.connectors.operation import ConnectionOperation, TargetRecord


def run_managed_action(
    action: str,
    managed: list[dict[str, Any]],
    args: dict[str, Any],
    *,
    client: ConnectorGatewayClient | None = None,
    session_id: str = "default",
    live_registry: LiveOperationRegistry | None = None,
) -> dict[str, Any]:
    gw = client or ConnectorGatewayClient()
    if action in ("status", "display"):
        connectors = gw.list_connectors()
        if managed:
            wanted = {m["slug"] for m in managed}
            connectors = [c for c in connectors if c.get("slug") in wanted]
        return {"success": True, "action": action, "connectors": connectors}

    if action == "rename":
        results: list[dict[str, Any]] = []
        for target in managed:
            alias = target.get("alias") or str(args.get("alias") or "").strip()
            if not alias:
                results.append({"slug": target["slug"], "success": False, "error": "Missing alias"})
            else:
                results.append(gw.rename_account(target["slug"], alias))
        return {"success": all(r.get("success") for r in results), "action": "rename", "results": results}

    # connect / reconnect driven by ConnectionOperation contract
    records = [
        TargetRecord(slug=t["slug"], kind="connector", account_alias=t.get("alias", ""))
        for t in managed
    ]
    op = ConnectionOperation.create(session_id=session_id, action=action, records=records)
    if live_registry is not None:
        live_registry.register(op)

    for target in managed:
        slug = target["slug"]
        acc = gw.get_account(slug)
        if action == "reconnect" and acc is not None and acc.connected:
            op.transition(slug, TargetState.initiated, actor=Actor.backend_watcher)
            op.transition(
                slug,
                TargetState.connected,
                actor=Actor.backend_watcher,
                tools=tuple(acc.tools.keys()),
            )
            continue

        init_res = gw.initiate_connect(slug, alias=target.get("alias", ""))
        url = str(init_res.get("connect_url") or "")
        op.transition(slug, TargetState.initiated, actor=Actor.backend_watcher, connect_url=url)
        if init_res.get("connected"):
            acc2 = gw.get_account(slug)
            op.transition(
                slug,
                TargetState.connected,
                actor=Actor.backend_watcher,
                tools=tuple(acc2.tools.keys()) if acc2 else (),
            )

    if op.is_all_resolved():
        return {"success": True, **op.settle(SettleReason.all_resolved)}
    return {
        "success": True,
        "op_id": op.op_id,
        "action": action,
        "settled": False,
        "targets": [r.to_dict() for r in op.targets.values()],
    }
