"""Bridge connecting ConnectorGatewayClient search/describe with DeferredToolCatalog."""

from __future__ import annotations

from typing import Any

from son.tools.connectors.gateway.client import ConnectorGatewayClient
from son.tools.connectors.gateway.names import parse_connector_name
from son.tools.deferral import DeferredToolCatalog, DeferredToolEntry


def connector_search_hits(
    query: str,
    client: ConnectorGatewayClient,
    *,
    catalog: DeferredToolCatalog | None = None,
) -> list[dict[str, Any]]:
    hits = client.search_tools(query)
    if catalog is not None:
        for h in hits:
            slug, tname = parse_connector_name(h["name"])
            catalog.register(
                DeferredToolEntry(
                    name=h["name"],
                    source=f"connector:{slug}",
                    description=h["description"],
                    parameters=h["parameters"],
                    toolset="connectors",
                    tags=(slug, tname, "connector"),
                    handler=lambda args, ctx, s=slug, t=tname: client.invoke_tool(s, t, args),
                    untrusted_output=True,
                )
            )
    return hits


def connector_describe(
    names: list[str],
    client: ConnectorGatewayClient,
    *,
    catalog: DeferredToolCatalog | None = None,
) -> list[dict[str, Any]]:
    described: list[dict[str, Any]] = []
    for name in names:
        info = client.describe_tool(name)
        if info is None:
            continue
        if catalog is not None and catalog.get(name) is None:
            slug, tname = parse_connector_name(name)
            catalog.register(
                DeferredToolEntry(
                    name=name,
                    source=f"connector:{slug}",
                    description=info["description"],
                    parameters=info["parameters"],
                    toolset="connectors",
                    handler=lambda args, ctx, s=slug, t=tname: client.invoke_tool(s, t, args),
                    untrusted_output=True,
                )
            )
        described.append(
            {
                "type": "function",
                "function": {
                    "name": info["name"],
                    "description": info["description"],
                    "parameters": info["parameters"],
                },
            }
        )
    return described
