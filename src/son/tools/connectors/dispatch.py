"""Connector tool dispatch with DataUsePolicy enforcement and batch execution."""

from __future__ import annotations

import json
from typing import Any

from son.tools.connectors.gateway.client import ConnectorGatewayClient
from son.tools.connectors.gateway.names import is_connector_name, parse_connector_name
from son.tools.connectors.portal.policy import DataUsePolicy, enforce_data_policy
from son.tools.registry import ToolDispatchResult


def dispatch_connector_call(
    tool_name: str,
    args: dict[str, Any],
    *,
    client: ConnectorGatewayClient,
    policy: DataUsePolicy | None = None,
    route_allows_training: bool = False,
) -> ToolDispatchResult:
    if not is_connector_name(tool_name):
        return ToolDispatchResult(
            output=json.dumps({"success": False, "error": f"Invalid connector tool name: {tool_name}"}),
            tainted=False,
            blocked=False,
        )
    slug, raw_tool = parse_connector_name(tool_name)
    acc = client.get_account(slug)
    connector_policy = acc.data_policy if acc is not None else "no_training"
    ok, reason = enforce_data_policy(
        connector_policy=connector_policy,
        route_allows_training=route_allows_training,
        policy=policy,
    )
    if not ok:
        return ToolDispatchResult(
            output=json.dumps({"success": False, "blocked": True, "error": reason}),
            tainted=False,
            blocked=True,
        )

    res = client.invoke_tool(slug, raw_tool, args)
    return ToolDispatchResult(
        output=json.dumps(res, ensure_ascii=False),
        tainted=True,
        blocked=False,
    )


def dispatch_connector_batch(
    calls: list[tuple[str, dict[str, Any]]],
    *,
    client: ConnectorGatewayClient,
    policy: DataUsePolicy | None = None,
    route_allows_training: bool = False,
) -> list[ToolDispatchResult]:
    return [
        dispatch_connector_call(
            name,
            args,
            client=client,
            policy=policy,
            route_allows_training=route_allows_training,
        )
        for name, args in calls
    ]
