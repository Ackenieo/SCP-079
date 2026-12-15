"""LightRAG MCP bridge server exposing LightRAG HTTP query/data/health tools over MCP."""

from __future__ import annotations

import argparse
import os
from typing import Any

import httpx

from mcp_servers.protocol import MCPServer, MCPTool
from son.llm import trust_env_for_url

_DEFAULT_LIGHTRAG_URL = "http://127.0.0.1:9621"


class LightRAGClient:
    """Thin HTTP client for a running LightRAG API server."""

    def __init__(
        self,
        base_url: str = _DEFAULT_LIGHTRAG_URL,
        *,
        api_key: str = "",
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def _client(self) -> httpx.Client:
        return httpx.Client(
            timeout=self.timeout,
            transport=self._transport,
            trust_env=trust_env_for_url(self.base_url),
        )

    def health(self) -> dict[str, Any]:
        url = f"{self.base_url}/health"
        with self._client() as client:
            resp = client.get(url, headers=self._headers())
            resp.raise_for_status()
            return resp.json()

    def query_data(
        self,
        query: str,
        *,
        mode: str = "mix",
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        hl_keywords: list[str] | None = None,
        ll_keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query, "mode": mode}
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if chunk_top_k is not None:
            payload["chunk_top_k"] = int(chunk_top_k)
        if hl_keywords:
            payload["hl_keywords"] = list(hl_keywords)
        if ll_keywords:
            payload["ll_keywords"] = list(ll_keywords)
        url = f"{self.base_url}/query/data"
        with self._client() as client:
            resp = client.post(url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            return resp.json()

    def query(
        self,
        query: str,
        *,
        mode: str = "mix",
        only_need_context: bool = False,
        include_references: bool = True,
        top_k: int | None = None,
        chunk_top_k: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query,
            "mode": mode,
            "stream": False,
            "only_need_context": bool(only_need_context),
            "include_references": bool(include_references),
        }
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if chunk_top_k is not None:
            payload["chunk_top_k"] = int(chunk_top_k)
        url = f"{self.base_url}/query"
        with self._client() as client:
            resp = client.post(url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            return resp.json()


def _compact_query_data(raw: dict[str, Any], *, max_items: int = 12) -> dict[str, Any]:
    """Keep LightRAG /query/data bounded for agent context while preserving chunk citations."""
    data = raw.get("data")
    if not isinstance(data, dict):
        return raw

    entities = list(data.get("entities") or [])
    relationships = list(data.get("relationships") or [])
    chunks = list(data.get("chunks") or [])
    references = list(data.get("references") or [])

    trimmed_chunks = [
        {
            "chunk_id": c.get("chunk_id", ""),
            "reference_id": c.get("reference_id", ""),
            "file_path": c.get("file_path", ""),
            "content": c.get("content", ""),
        }
        if isinstance(c, dict)
        else c
        for c in chunks[:max_items]
    ]

    return {
        "status": raw.get("status", "success"),
        "message": raw.get("message", ""),
        "counts": {
            "entities": len(entities),
            "relationships": len(relationships),
            "chunks": len(chunks),
            "references": len(references),
        },
        "data": {
            "entities": entities[:max_items],
            "relationships": relationships[:max_items],
            "chunks": trimmed_chunks,
            "references": references,
        },
        "metadata": raw.get("metadata") or {},
    }


def build_lightrag_mcp_server(client: LightRAGClient | None = None) -> MCPServer:
    """Construct the stdio/in-process MCPServer bridging LightRAG endpoints."""
    rag = client or LightRAGClient(
        base_url=os.environ.get("LIGHTRAG_URL", _DEFAULT_LIGHTRAG_URL),
        api_key=os.environ.get("LIGHTRAG_API_KEY", ""),
    )
    server = MCPServer("lightrag-mcp")

    def _query_data_handler(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            return {"ok": False, "error": "query must be a non-empty string"}
        mode = str(args.get("mode") or "mix")
        top_k = args.get("top_k")
        chunk_top_k = args.get("chunk_top_k")
        try:
            raw = rag.query_data(
                query,
                mode=mode,
                top_k=int(top_k) if top_k is not None else None,
                chunk_top_k=int(chunk_top_k) if chunk_top_k is not None else None,
            )
            return _compact_query_data(raw)
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _query_handler(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        if not query:
            return {"ok": False, "error": "query must be a non-empty string"}
        mode = str(args.get("mode") or "mix")
        only_need_context = bool(args.get("only_need_context", False))
        top_k = args.get("top_k")
        chunk_top_k = args.get("chunk_top_k")
        try:
            return rag.query(
                query,
                mode=mode,
                only_need_context=only_need_context,
                top_k=int(top_k) if top_k is not None else None,
                chunk_top_k=int(chunk_top_k) if chunk_top_k is not None else None,
            )
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def _health_handler(args: dict[str, Any]) -> dict[str, Any]:
        del args
        try:
            return rag.health()
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    server.register_tool(
        MCPTool(
            name="lightrag_query_data",
            description=(
                "Retrieve structured knowledge graph entities, relationships, text chunks "
                "with chunk_id/file_path citations, and references from LightRAG."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query text"},
                    "mode": {
                        "type": "string",
                        "enum": ["mix", "hybrid", "local", "global", "naive"],
                        "default": "mix",
                    },
                    "top_k": {"type": "integer"},
                    "chunk_top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_query_data_handler,
        )
    )
    server.register_tool(
        MCPTool(
            name="lightrag_query",
            description=(
                "Run a LightRAG retrieval-augmented query returning an answer and source references, "
                "or raw assembled context when only_need_context is true."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question or query text"},
                    "mode": {
                        "type": "string",
                        "enum": ["mix", "hybrid", "local", "global", "naive"],
                        "default": "mix",
                    },
                    "only_need_context": {"type": "boolean", "default": False},
                    "top_k": {"type": "integer"},
                    "chunk_top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_query_handler,
        )
    )
    server.register_tool(
        MCPTool(
            name="lightrag_health",
            description="Check LightRAG service health, storage status, and active model configuration.",
            input_schema={"type": "object", "properties": {}},
            handler=_health_handler,
        )
    )
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="lightrag-mcp bridge server")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LIGHTRAG_URL", _DEFAULT_LIGHTRAG_URL),
        help="LightRAG HTTP server base URL",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("LIGHTRAG_API_KEY", ""),
        help="Optional LightRAG API key",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    client = LightRAGClient(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.timeout,
    )
    build_lightrag_mcp_server(client).serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
