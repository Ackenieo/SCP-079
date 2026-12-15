"""Governed MCP package with ATK-04 docstring poisoning & ATK-05 schema lock."""

from son.tools.mcp.manager import MCPClient, MCPManager, client_from_config, register_mcp_tools
from son.tools.mcp.models import MCPError, MCPServerRecord, MCPToolDefinition
from son.tools.mcp.policy import (
    MCPSchemaLockStore,
    SchemaVerifyResult,
    compute_tool_schema_hash,
    scan_mcp_tool_docstring,
)
from son.tools.mcp.tool import register_mcp_inspection_tools
from son.tools.mcp.transport import (
    HTTPMCPTransport,
    InProcessMCPTransport,
    MCPTransport,
    StdioMCPTransport,
)

__all__ = [
    "MCPError",
    "MCPToolDefinition",
    "MCPServerRecord",
    "MCPSchemaLockStore",
    "SchemaVerifyResult",
    "compute_tool_schema_hash",
    "scan_mcp_tool_docstring",
    "MCPTransport",
    "InProcessMCPTransport",
    "HTTPMCPTransport",
    "StdioMCPTransport",
    "MCPClient",
    "MCPManager",
    "client_from_config",
    "register_mcp_tools",
    "register_mcp_inspection_tools",
]
