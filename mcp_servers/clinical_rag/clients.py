"""OpenAI-compatible embedding client and Cohere/Jina/BGE HTTP reranker client."""

from __future__ import annotations

from typing import Sequence

import httpx

from son.llm import trust_env_for_url


class OpenAICompatEmbedder:
    """Batched embedding client calling POST {base_url}/embeddings."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        batch_size: int = 32,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.batch_size = max(1, batch_size)
        self.timeout = timeout
        self._transport = transport

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        vectors: list[list[float]] = []
        with httpx.Client(
            timeout=self.timeout,
            transport=self._transport,
            trust_env=trust_env_for_url(url),
        ) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                resp = client.post(
                    url,
                    headers=headers,
                    json={"model": self.model, "input": batch},
                )
                resp.raise_for_status()
                data = resp.json().get("data") or []
                if len(data) != len(batch):
                    raise ValueError(
                        f"Embedding count mismatch: sent {len(batch)}, got {len(data)}"
                    )
                ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
                for item in ordered:
                    vectors.append([float(v) for v in item["embedding"]])
        return vectors

    def embed_one(self, text: str) -> list[float]:
        res = self.embed_texts([text])
        return res[0] if res else []


class HTTPReranker:
    """Reranker client compatible with Cohere / Jina / BGE-Reranker / TEI /rerank."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "",
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._transport = transport

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        url = f"{self.base_url}/rerank"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n or len(documents),
        }
        with httpx.Client(
            timeout=self.timeout,
            transport=self._transport,
            trust_env=trust_env_for_url(url),
        ) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            payload = resp.json()
        raw_results = payload.get("results") or []
        scored = [
            (int(item["index"]), float(item.get("relevance_score", item.get("score", 0.0))))
            for item in raw_results
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored
