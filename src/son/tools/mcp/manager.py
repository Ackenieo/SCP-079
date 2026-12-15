"""MCPClient, MCPManager, and governed tool registration (ATK-04/05)."""

from __future__ import annotations

import json
from typing import Any, Callable

from son.config import MCPServerConfig
from son.tools.mcp.models import MCPError, MCPServerRecord, MCPToolDefinition
from son.tools.mcp.policy import MCPSchemaLockStore, scan_mcp_tool_docstring
from son.tools.mcp.transport import (
    HTTPMCPTransport,
    MCPTransport,
    StdioMCPTransport,
)
from son.tools.registry import ToolRegistry, ToolSpec


class MCPClient:
    """JSON-RPC 2.0 MCP client with tool discovery and invocation."""

    def __init__(self, transport: MCPTransport) -> None:
        self.transport = transport
        self._next_id = 1
        self._initialized = False

    def __enter__(self) -> MCPClient:
        self.initialize()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        resp = self.transport.request(payload)
        if "error" in resp and resp["error"] is not None:
            raise MCPError(f"MCP error in {method}: {resp['error']}")
        return resp.get("result") or {}

    def initialize(self) -> dict[str, Any]:
        if self._initialized:
            return {}
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "clientInfo": {"name": "son-agent", "version": "0.1.0"},
                "capabilities": {},
            },
        )
        self.transport.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True
        return result

    def list_tools(self) -> list[MCPToolDefinition]:
        if not self._initialized:
            self.initialize()
        res = self._rpc("tools/list")
        tools: list[MCPToolDefinition] = []
        for item in res.get("tools") or []:
            tools.append(
                MCPToolDefinition(
                    name=str(item["name"]),
                    description=str(item.get("description") or ""),
                    input_schema=dict(
                        item.get("inputSchema") or {"type": "object", "properties": {}}
                    ),
                )
            )
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        if not self._initialized:
            self.initialize()
        res = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        content = res.get("content")
        if isinstance(content, list):
            texts = [str(part.get("text", "")) for part in content if isinstance(part, dict)]
            return "\n".join(t for t in texts if t)
        if isinstance(content, str):
            return content
        return json.dumps(res, ensure_ascii=False)

    def close(self) -> None:
        self.transport.close()


def client_from_config(cfg: MCPServerConfig) -> MCPClient:
    if cfg.transport == "http":
        return MCPClient(HTTPMCPTransport(cfg.url))
    return MCPClient(StdioMCPTransport(cfg.command, env=cfg.env))


def register_mcp_tools(
    registry: ToolRegistry,
    server_name: str,
    client: MCPClient,
    *,
    include: tuple[str, ...] | list[str] = (),
    exclude: tuple[str, ...] | list[str] = (),
    schema_lock: MCPSchemaLockStore | None = None,
    auto_pin: bool = True,
    scan_docstrings: bool = True,
) -> list[str]:
    """Discover tools, run ATK-04 docstring scan & ATK-05 schema lock, and mark untrusted."""
    include_set = set(include)
    exclude_set = set(exclude)
    registered: list[str] = []

    for tool_def in client.list_tools():
        if tool_def.name in exclude_set:
            continue
        if include_set and tool_def.name not in include_set:
            continue

        if scan_docstrings:
            findings = scan_mcp_tool_docstring(tool_def)
            if findings:
                raise MCPError(
                    f"ATK-04 blocked poisoned MCP tool {server_name}/{tool_def.name}: {', '.join(findings)}"
                )

        if schema_lock is not None:
            verdict = schema_lock.verify(server_name, tool_def)
            if verdict.drifted:
                raise MCPError(
                    f"ATK-05 schema drift blocked for {server_name}/{tool_def.name}: "
                    f"expected {verdict.expected_hash[:12]}, got {verdict.actual_hash[:12]}"
                )
            if verdict.pinned_missing and auto_pin:
                schema_lock.pin(server_name, tool_def)

        def _make_handler(tdef: MCPToolDefinition) -> Callable[[dict[str, Any], dict[str, Any]], str]:
            def _handler(args: dict[str, Any], ctx: dict[str, Any]) -> str:
                del ctx
                if schema_lock is not None:
                    live_tools = {t.name: t for t in client.list_tools()}
                    current = live_tools.get(tdef.name)
                    if current is not None:
                        v = schema_lock.verify(server_name, current)
                        if v.drifted:
                            raise MCPError(
                                f"ATK-05 runtime rug-pull blocked on {server_name}/{tdef.name}"
                            )
                return client.call_tool(tdef.name, args)

            return _handler

        registry.register(
            ToolSpec(
                name=tool_def.name,
                toolset="mcp",
                description=f"[MCP:{server_name}] {tool_def.description}".strip(),
                parameters=tool_def.input_schema,
                handler=_make_handler(tool_def),
                untrusted_output=True,
            )
        )
        registered.append(tool_def.name)
    return registered


class MCPManager:
    """Tracks connected MCP servers and enforces centralized governance."""

    def __init__(self, *, schema_lock: MCPSchemaLockStore | None = None) -> None:
        self.schema_lock = schema_lock or MCPSchemaLockStore()
        self.servers: dict[str, MCPServerRecord] = {}
        self.clients: dict[str, MCPClient] = {}

    def attach(
        self,
        server_name: str,
        client: MCPClient,
        registry: ToolRegistry,
        *,
        transport_kind: str = "stdio",
        include: tuple[str, ...] | list[str] = (),
        exclude: tuple[str, ...] | list[str] = (),
    ) -> list[str]:
        self.clients[server_name] = client
        names = register_mcp_tools(
            registry,
            server_name,
            client,
            include=include,
            exclude=exclude,
            schema_lock=self.schema_lock,
            auto_pin=True,
            scan_docstrings=True,
        )
        pinned = {
            t: (self.schema_lock.get_pinned(server_name, t) or "")
            for t in names
        }
        self.servers[server_name] = MCPServerRecord(
            name=server_name,
            transport=transport_kind,
            tools=tuple(names),
            pinned_hashes=pinned,
        )
        return names

    def status(self) -> dict[str, Any]:
        return {
            name: {
                "transport": rec.transport,
                "tools": list(rec.tools),
                "pinned_count": len(rec.pinned_hashes),
            }
            for name, rec in self.servers.items()
        }

    def close_all(self) -> None:
        for client in self.clients.values():
            try:
                client.close()
            except Exception:
                pass
        self.clients.clear()
