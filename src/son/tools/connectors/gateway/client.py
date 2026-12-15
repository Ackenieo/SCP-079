"""HTTP & in-memory client for hosted app connector gateway."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from son.tools.connectors.gateway.config import ConnectorGatewayConfig
from son.tools.connectors.gateway.names import make_connector_tool_name


@dataclass
class ConnectorAccount:
    slug: str
    connected: bool = False
    account_id: str = ""
    alias: str = ""
    data_policy: str = "no_training"
    connect_url: str = ""
    tools: dict[str, dict[str, Any]] = field(default_factory=dict)


class ConnectorGatewayClient:
    """Talks to a hosted Connector Gateway over httpx, or runs an in-memory local registry."""

    def __init__(
        self,
        config: ConnectorGatewayConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        accounts: dict[str, ConnectorAccount] | None = None,
    ) -> None:
        self.config = config or ConnectorGatewayConfig()
        self._transport = transport
        self._accounts: dict[str, ConnectorAccount] = dict(accounts or {})

    def register_local_account(self, account: ConnectorAccount) -> None:
        self._accounts[account.slug] = account

    def _use_http(self) -> bool:
        return bool(self.config.base_url.strip())

    def list_connectors(self) -> list[dict[str, Any]]:
        if self._use_http():
            with httpx.Client(timeout=self.config.timeout_seconds, transport=self._transport) as client:
                resp = client.get(f"{self.config.base_url.rstrip('/')}/connectors")
                resp.raise_for_status()
                return list(resp.json().get("connectors") or [])
        return [
            {
                "slug": acc.slug,
                "connected": acc.connected,
                "account_id": acc.account_id,
                "alias": acc.alias,
                "data_policy": acc.data_policy,
                "tools": list(acc.tools.keys()),
            }
            for acc in self._accounts.values()
        ]

    def get_account(self, slug: str) -> ConnectorAccount | None:
        if self._use_http():
            for row in self.list_connectors():
                if row.get("slug") == slug:
                    return ConnectorAccount(
                        slug=slug,
                        connected=bool(row.get("connected")),
                        account_id=str(row.get("account_id", "")),
                        alias=str(row.get("alias", "")),
                        data_policy=str(row.get("data_policy", "no_training")),
                    )
            return None
        return self._accounts.get(slug)

    def initiate_connect(self, slug: str, *, alias: str = "") -> dict[str, Any]:
        if self._use_http():
            with httpx.Client(timeout=self.config.timeout_seconds, transport=self._transport) as client:
                resp = client.post(
                    f"{self.config.base_url.rstrip('/')}/connectors/{slug}/connect",
                    json={"alias": alias},
                )
                resp.raise_for_status()
                return resp.json()
        acc = self._accounts.setdefault(slug, ConnectorAccount(slug=slug))
        if alias:
            acc.alias = alias
        url = acc.connect_url or f"https://portal.local/connect/{slug}?state={uuid.uuid4().hex[:8]}"
        acc.connect_url = url
        return {"slug": slug, "connect_url": url, "connected": acc.connected}

    def rename_account(self, slug: str, alias: str) -> dict[str, Any]:
        if self._use_http():
            with httpx.Client(timeout=self.config.timeout_seconds, transport=self._transport) as client:
                resp = client.post(
                    f"{self.config.base_url.rstrip('/')}/connectors/{slug}/rename",
                    json={"alias": alias},
                )
                resp.raise_for_status()
                return resp.json()
        acc = self._accounts.get(slug)
        if acc is None:
            return {"success": False, "error": f"Unknown connector: {slug}"}
        acc.alias = alias
        return {"success": True, "slug": slug, "alias": alias}

    def search_tools(self, query: str) -> list[dict[str, Any]]:
        q = query.strip().lower()
        hits: list[dict[str, Any]] = []
        for acc in self._accounts.values():
            for tname, tdef in acc.tools.items():
                full_name = make_connector_tool_name(acc.slug, tname)
                desc = str(tdef.get("description", ""))
                if not q or q in full_name.lower() or q in desc.lower():
                    hits.append(
                        {
                            "name": full_name,
                            "slug": acc.slug,
                            "description": desc,
                            "parameters": tdef.get("parameters") or {"type": "object", "properties": {}},
                        }
                    )
        return hits

    def describe_tool(self, full_name: str) -> dict[str, Any] | None:
        for hit in self.search_tools(""):
            if hit["name"] == full_name:
                return hit
        return None

    def invoke_tool(self, slug: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._use_http():
            with httpx.Client(timeout=self.config.timeout_seconds, transport=self._transport) as client:
                resp = client.post(
                    f"{self.config.base_url.rstrip('/')}/connectors/{slug}/tools/{tool_name}",
                    json={"arguments": args},
                )
                resp.raise_for_status()
                return resp.json()
        acc = self._accounts.get(slug)
        if acc is None or not acc.connected:
            return {
                "success": False,
                "error_code": "CONNECTION_REQUIRED",
                "slug": slug,
                "message": f"Connector {slug!r} is not connected. Call manage_connections(action='connect', connectors=['{slug}']).",
            }
        tdef = acc.tools.get(tool_name)
        if tdef is None:
            return {"success": False, "error": f"Unknown tool {tool_name!r} on connector {slug!r}"}
        handler = tdef.get("handler")
        if callable(handler):
            return {"success": True, "slug": slug, "tool": tool_name, "result": handler(args)}
        return {"success": True, "slug": slug, "tool": tool_name, "result": {"echo": args}}
