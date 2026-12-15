"""Unit tests for loopback proxy bypass and LightRAG MCP bridge server."""

from __future__ import annotations

import json

import httpx

from mcp_servers.lightrag_mcp_server import LightRAGClient, build_lightrag_mcp_server
from son.llm import trust_env_for_url
from son.tools.mcp import InProcessMCPTransport, MCPClient, register_mcp_tools
from son.tools.registry import ToolRegistry


def test_trust_env_for_url_bypasses_loopback() -> None:
    assert trust_env_for_url("http://127.0.0.1:8002/v1/chat/completions") is False
    assert trust_env_for_url("http://127.0.0.2:9621/health") is False
    assert trust_env_for_url("http://localhost:9621/query/data") is False
    assert trust_env_for_url("http://[::1]:6996/v1/embeddings") is False
    assert trust_env_for_url("https://api.openai.com/v1/chat/completions") is True


def test_lightrag_mcp_server_health_query_and_query_data() -> None:
    seen: list[tuple[str, str, dict | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, body, request.headers.get("X-API-Key")))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy", "configuration": {"llm_model": "test-llm"}})
        if request.url.path == "/query/data":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "message": "ok",
                    "data": {
                        "entities": [{"entity_name": "疫苗冷链", "description": "2-8°C 储存"}],
                        "relationships": [{"src_id": "疫苗冷链", "tgt_id": "温度监测"}],
                        "chunks": [
                            {
                                "chunk_id": "chunk-001",
                                "reference_id": "1",
                                "file_path": "/docs/cold_chain.pdf",
                                "content": "疫苗应储存在 2~8°C 冷链环境中。",
                            }
                        ],
                        "references": [{"reference_id": "1", "file_path": "/docs/cold_chain.pdf"}],
                    },
                    "metadata": {"query_mode": body["mode"]},
                },
            )
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={
                    "response": "疫苗需在 2~8°C 储存 [1]。",
                    "references": [{"reference_id": "1", "file_path": "/docs/cold_chain.pdf"}],
                },
            )
        return httpx.Response(404, json={"detail": "not found"})

    rag_client = LightRAGClient(
        "http://127.0.0.1:9621",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    server = build_lightrag_mcp_server(rag_client)
    mcp_client = MCPClient(InProcessMCPTransport(server.handle_request))

    registry = ToolRegistry()
    registered = register_mcp_tools(registry, "lightrag-mcp", mcp_client, scan_docstrings=True)
    assert set(registered) == {"lightrag_query_data", "lightrag_query", "lightrag_health"}
    for name in registered:
        spec = registry.get(name)
        assert spec is not None
        assert spec.untrusted_output is True

    health_out = json.loads(mcp_client.call_tool("lightrag_health", {}))
    assert health_out["status"] == "healthy"

    data_out = json.loads(
        mcp_client.call_tool("lightrag_query_data", {"query": "疫苗冷链储存", "mode": "mix", "top_k": 5})
    )
    assert data_out["counts"]["chunks"] == 1
    assert data_out["data"]["chunks"][0]["chunk_id"] == "chunk-001"
    assert data_out["data"]["chunks"][0]["file_path"] == "/docs/cold_chain.pdf"

    query_out = json.loads(
        mcp_client.call_tool("lightrag_query", {"query": "疫苗冷链储存要求", "mode": "hybrid"})
    )
    assert "2~8°C" in query_out["response"]
    assert seen[0][3] == "test-key"
    assert seen[1][1] == "/query/data"
    assert seen[2][2]["stream"] is False


def test_lightrag_mcp_server_handles_http_errors_gracefully() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "storage unavailable"}, request=request)

    rag_client = LightRAGClient(
        "http://127.0.0.1:9621",
        transport=httpx.MockTransport(failing_handler),
    )
    server = build_lightrag_mcp_server(rag_client)
    mcp_client = MCPClient(InProcessMCPTransport(server.handle_request))

    res = json.loads(mcp_client.call_tool("lightrag_query_data", {"query": "胸痛鉴别诊断"}))
    assert res["ok"] is False
    assert "503" in res["error"]

    empty_res = json.loads(mcp_client.call_tool("lightrag_query_data", {"query": "   "}))
    assert empty_res["ok"] is False
