"""Backward-compatibility facade re-exporting from ``son.tools.mcp``."""

from son.tools.mcp import (
    HTTPMCPTransport,
    InProcessMCPTransport,
    MCPClient,
    MCPError,
    MCPToolDefinition,
    MCPTransport,
    StdioMCPTransport,
    client_from_config,
    register_mcp_tools,
)

__all__ = [
    "MCPTransport",
    "InProcessMCPTransport",
    "HTTPMCPTransport",
    "StdioMCPTransport",
    "MCPClient",
    "MCPError",
    "MCPToolDefinition",
    "client_from_config",
    "register_mcp_tools",
]
