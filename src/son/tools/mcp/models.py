"""MCP models and exception types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class MCPError(RuntimeError):
    """Raised when an MCP transport, policy check, or JSON-RPC call fails."""


@dataclass(frozen=True)
class MCPToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class MCPServerRecord:
    name: str
    transport: str
    tools: tuple[str, ...] = ()
    pinned_hashes: dict[str, str] = field(default_factory=dict)
