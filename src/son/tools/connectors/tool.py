"""Connector tools registration (manage_connections, manage_catalog) — companion mode only."""

from __future__ import annotations

from typing import Any

from son.tools.connectors.catalog import CatalogRegistry
from son.tools.connectors.catalog_tool import MANAGE_CATALOG_SCHEMA, manage_catalog
from son.tools.connectors.gateway.client import ConnectorGatewayClient
from son.tools.connectors.managed import run_managed_action
from son.tools.connectors.mcp import run_mcp_operation
from son.tools.connectors.targets import ALL_ACTIONS, MCP_ACTIONS, normalize_targets, validate_action
from son.tools.registry import ToolRegistry, ToolSpec

MANAGE_CONNECTIONS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": list(ALL_ACTIONS),
            "default": "status",
        },
        "connectors": {
            "type": "array",
            "items": {
                "anyOf": [
                    {"type": "string"},
                    {
                        "type": "object",
                        "properties": {
                            "slug": {"type": "string"},
                            "alias": {"type": "string"},
                            "mcp": {"type": "boolean"},
                        },
                        "required": ["slug"],
                    },
                ]
            },
        },
        "alias": {"type": "string"},
    },
    "required": ["action"],
}


def manage_connections(
    args: dict[str, Any],
    *,
    client: ConnectorGatewayClient | None = None,
    mcp_backend: Any = None,
    session_id: str = "default",
) -> dict[str, Any]:
    action = str(args.get("action") or "status").strip().lower()
    managed, mcp_targets, target_err = normalize_targets(args.get("connectors"))
    if target_err:
        return {"success": False, "error": target_err}
    action_err = validate_action(action, managed, mcp_targets)
    if action_err:
        return {"success": False, "error": action_err}

    if action in MCP_ACTIONS:
        return run_mcp_operation(
            mcp_targets,
            action,
            session_id=session_id,
            mcp_backend=mcp_backend,
        )
    return run_managed_action(
        action,
        managed,
        args,
        client=client,
        session_id=session_id,
    )


def register_connector_tools(
    registry: ToolRegistry,
    *,
    client: ConnectorGatewayClient | None = None,
    catalog_registry: CatalogRegistry | None = None,
) -> None:
    def _is_companion(ctx: dict[str, Any]) -> bool:
        return ctx.get("mode", "companion") == "companion"

    def _handle_connections(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return manage_connections(
            args,
            client=ctx.get("connector_client") or client,
            mcp_backend=ctx.get("mcp_connect_backend"),
            session_id=str(ctx.get("session_id") or "default"),
        )

    def _handle_catalog(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return manage_catalog(
            args,
            registry=ctx.get("catalog_registry") or catalog_registry,
            session_id=str(ctx.get("session_id") or "default"),
        )

    registry.register(
        ToolSpec(
            name="manage_connections",
            toolset="connectors",
            description=(
                "Manage hosted connector accounts (status/display/connect/reconnect/rename) "
                "and local MCP servers (enable/authorize). Disconnecting accounts is user-only."
            ),
            parameters=MANAGE_CONNECTIONS_SCHEMA,
            handler=_handle_connections,
            check_fn=_is_companion,
        )
    )
    registry.register(
        ToolSpec(
            name="manage_catalog",
            toolset="connectors",
            description="Search, inspect, install, or enable catalog plugins and skills.",
            parameters=MANAGE_CATALOG_SCHEMA,
            handler=_handle_catalog,
            check_fn=_is_companion,
        )
    )
