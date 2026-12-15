"""Tools package facade with domain packages and deferred/connector boundaries."""

from son.tools.arg_coercion import coerce_tool_args, sanitize_tool_schema
from son.tools.builtins import discover_builtin_tools, register_builtin_tools
from son.tools.deferral import DeferredToolCatalog, DeferredToolEntry, register_deferral_tools
from son.tools.mcp import (
    HTTPMCPTransport,
    InProcessMCPTransport,
    MCPClient,
    MCPError,
    MCPManager,
    MCPSchemaLockStore,
    MCPToolDefinition,
    StdioMCPTransport,
    client_from_config,
    register_mcp_tools,
)
from son.tools.output_limits import ToolResultStorage, strip_ansi
from son.tools.registry import ToolDispatchResult, ToolRegistry, ToolSpec
from son.tools.toolsets import TOOLSETS, resolve_toolsets

__all__ = [
    "TOOLSETS",
    "resolve_toolsets",
    "ToolDispatchResult",
    "ToolRegistry",
    "ToolSpec",
    "coerce_tool_args",
    "sanitize_tool_schema",
    "ToolResultStorage",
    "strip_ansi",
    "DeferredToolCatalog",
    "DeferredToolEntry",
    "register_deferral_tools",
    "discover_builtin_tools",
    "register_builtin_tools",
    "MCPClient",
    "MCPManager",
    "MCPSchemaLockStore",
    "MCPError",
    "MCPToolDefinition",
    "InProcessMCPTransport",
    "HTTPMCPTransport",
    "StdioMCPTransport",
    "client_from_config",
    "register_mcp_tools",
]
