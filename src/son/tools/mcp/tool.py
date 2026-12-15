"""MCP inspection tool registration (mcp_status)."""

from __future__ import annotations

from typing import Any

from son.tools.mcp.manager import MCPManager
from son.tools.registry import ToolRegistry, ToolSpec


def register_mcp_inspection_tools(
    registry: ToolRegistry,
    manager: MCPManager | None = None,
) -> None:
    def _handle_status(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del args
        mgr = ctx.get("mcp_manager") or manager
        if mgr is None:
            return {"success": True, "servers": {}}
        return {"success": True, "servers": mgr.status()}

    registry.register(
        ToolSpec(
            name="mcp_status",
            toolset="mcp",
            description="Inspect attached MCP servers, registered tools, and schema lock counts.",
            parameters={"type": "object", "properties": {}},
            handler=_handle_status,
        )
    )
