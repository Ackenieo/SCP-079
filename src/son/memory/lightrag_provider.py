"""Optional external LightRAG MemoryProvider backed by a running LightRAG HTTP API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from son.config import RuntimeMode
from son.llm import trust_env_for_url
from son.memory.provider import MemoryProvider, RecallStatus


class LightRAGMemoryProvider(MemoryProvider):
    """External long-term semantic/graph recall provider backed by LightRAG ``/query/data``.

    Read-only prefetch provider: retrieves entities, relationships, and citable chunks
    for companion turns without ever mutating ``CLINICAL_FACTS.json`` (ATK-06 safe).
    """

    is_external = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9621",
        *,
        api_key: str = "",
        query_mode: str = "mix",
        top_k: int = 5,
        chunk_top_k: int = 4,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.query_mode = query_mode
        self.top_k = top_k
        self.chunk_top_k = chunk_top_k
        self.timeout = timeout
        self._transport = transport
        self._enabled = False
        self._last_status: RecallStatus | None = None

    @property
    def name(self) -> str:
        return "lightrag"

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

    def initialize(
        self,
        session_id: str,
        *,
        son_home: Path,
        mode: RuntimeMode,
        **kwargs: Any,
    ) -> None:
        del session_id, son_home, kwargs
        self._enabled = mode == "companion"

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        del session_id
        self._last_status = None
        if not self._enabled or not query.strip():
            return ""
        payload = {
            "query": query.strip(),
            "mode": self.query_mode,
            "top_k": self.top_k,
            "chunk_top_k": self.chunk_top_k,
        }
        with self._client() as client:
            resp = client.post(
                f"{self.base_url}/query/data",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()

        data = body.get("data") or {}
        chunks = list(data.get("chunks") or [])[: self.chunk_top_k]
        entities = list(data.get("entities") or [])[: self.top_k]
        if not chunks and not entities:
            return ""

        lines: list[str] = []
        for ent in entities:
            if isinstance(ent, dict):
                ename = str(ent.get("entity_name") or "").strip()
                desc = str(ent.get("description") or "").strip()
                if ename:
                    lines.append(f"- Entity {ename}: {desc[:200]}")
        for ch in chunks:
            if isinstance(ch, dict):
                cid = str(ch.get("chunk_id") or "")
                fp = str(ch.get("file_path") or "")
                text = str(ch.get("content") or "").strip().replace("\n", " ")
                if text:
                    lines.append(f"- Chunk[{cid}] ({fp}): {text[:320]}")

        if not lines:
            return ""
        self._last_status = RecallStatus(
            provider_label="lightrag",
            count=len(chunks) or len(entities),
        )
        return "\n".join(lines)

    def last_recall_status(self) -> RecallStatus | None:
        return self._last_status

    def health(self) -> dict[str, Any]:
        try:
            with self._client() as client:
                resp = client.get(f"{self.base_url}/health", headers=self._headers())
                resp.raise_for_status()
                payload = resp.json()
            return {
                "provider": self.name,
                "ok": payload.get("status") == "healthy",
                "base_url": self.base_url,
                "status": payload.get("status", "unknown"),
            }
        except Exception as exc:
            return {
                "provider": self.name,
                "ok": False,
                "base_url": self.base_url,
                "error": f"{type(exc).__name__}: {exc}",
            }
