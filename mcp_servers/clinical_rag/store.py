"""SQLite persistent corpus/vector store and hybrid BM25 + Dense + RRF + Reranker retriever."""

from __future__ import annotations

import json
import math
import sqlite3
from array import array
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from mcp_servers.clinical_rag.chunker import KnowledgeChunk, tokenize_medical
from mcp_servers.clinical_rag.clients import HTTPReranker, OpenAICompatEmbedder

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,
    source TEXT NOT NULL,
    section TEXT NOT NULL,
    specialty TEXT NOT NULL,
    evidence_level TEXT NOT NULL,
    text TEXT NOT NULL,
    red_flags_json TEXT NOT NULL DEFAULT '[]',
    embedding_blob BLOB,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_specialty ON chunks(specialty);
CREATE INDEX IF NOT EXISTS idx_chunks_source_seq ON chunks(source, seq);

CREATE TABLE IF NOT EXISTS chunks_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _pack_floats(vec: Sequence[float]) -> bytes:
    arr = array("f", (float(x) for x in vec))
    return arr.tobytes()


def _unpack_floats(blob: bytes | None) -> list[float]:
    if not blob:
        return []
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class PersistentClinicalStore:
    """SQLite persistent clinical knowledge & IEEE-754 float32 vector store."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()
        self._version = 0

    def __enter__(self) -> PersistentClinicalStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    @property
    def version(self) -> int:
        return self._version

    def upsert_chunks(
        self,
        chunks: Sequence[KnowledgeChunk],
        *,
        embedder: OpenAICompatEmbedder | None = None,
    ) -> int:
        if not chunks:
            return 0
        embeddings: list[list[float]] | None = None
        if embedder is not None:
            texts = [
                f"{ch.source} {ch.section} {ch.specialty} {ch.text} {' '.join(ch.red_flags)}"
                for ch in chunks
            ]
            embeddings = embedder.embed_texts(texts)

        now = datetime.now(timezone.utc).isoformat()
        row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) AS max_seq FROM chunks").fetchone()
        seq = int(row["max_seq"])
        for idx, ch in enumerate(chunks):
            seq += 1
            blob = _pack_floats(embeddings[idx]) if embeddings is not None else None
            self._conn.execute(
                """
                INSERT INTO chunks(
                    chunk_id, seq, source, section, specialty, evidence_level,
                    text, red_flags_json, embedding_blob, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    source = excluded.source,
                    section = excluded.section,
                    specialty = excluded.specialty,
                    evidence_level = excluded.evidence_level,
                    text = excluded.text,
                    red_flags_json = excluded.red_flags_json,
                    embedding_blob = COALESCE(excluded.embedding_blob, chunks.embedding_blob),
                    created_at = excluded.created_at
                """,
                (
                    ch.chunk_id,
                    seq,
                    ch.source,
                    ch.section,
                    ch.specialty,
                    ch.evidence_level,
                    ch.text,
                    json.dumps(list(ch.red_flags), ensure_ascii=False),
                    blob,
                    now,
                ),
            )
        self._conn.commit()
        self._version += 1
        return len(chunks)

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> KnowledgeChunk:
        return KnowledgeChunk(
            chunk_id=str(row["chunk_id"]),
            source=str(row["source"]),
            section=str(row["section"]),
            specialty=str(row["specialty"]),
            evidence_level=str(row["evidence_level"]),
            text=str(row["text"]),
            red_flags=tuple(json.loads(row["red_flags_json"])),
        )

    def get_chunk(self, chunk_id: str) -> KnowledgeChunk | None:
        row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        return self._row_to_chunk(row) if row is not None else None

    def get_neighbor_chunks(self, chunk_id: str, *, window: int = 1) -> list[KnowledgeChunk]:
        target = self._conn.execute(
            "SELECT source, seq FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if target is None:
            return []
        rows = self._conn.execute(
            """
            SELECT * FROM chunks
            WHERE source = ? AND seq BETWEEN ? AND ?
            ORDER BY seq ASC
            """,
            (target["source"], int(target["seq"]) - window, int(target["seq"]) + window),
        ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def count_chunks(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"])

    def list_specialties(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT specialty FROM chunks ORDER BY specialty ASC"
        ).fetchall()
        return [str(r["specialty"]) for r in rows]

    def load_all_chunks(self) -> list[KnowledgeChunk]:
        rows = self._conn.execute("SELECT * FROM chunks ORDER BY seq ASC").fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def load_all_with_vectors(self) -> list[tuple[KnowledgeChunk, list[float]]]:
        rows = self._conn.execute("SELECT * FROM chunks ORDER BY seq ASC").fetchall()
        return [(self._row_to_chunk(r), _unpack_floats(r["embedding_blob"])) for r in rows]


class HybridClinicalRetriever:
    """Bilingual BM25 + stored Dense vectors + RRF + HTTP/lexical Reranker."""

    def __init__(
        self,
        store: PersistentClinicalStore,
        *,
        embedder: OpenAICompatEmbedder | None = None,
        reranker: HTTPReranker | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self._indexed_version = -1
        self._chunks: list[KnowledgeChunk] = []
        self._vectors: list[list[float]] = []
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: dict[str, int] = defaultdict(int)
        self._avgdl = 1.0
        self._ensure_index()

    def _ensure_index(self) -> None:
        if self._indexed_version == self.store.version and self._chunks:
            return
        pairs = self.store.load_all_with_vectors()
        self._chunks = [c for c, _ in pairs]
        self._vectors = [v for _, v in pairs]
        self._doc_tokens = []
        self._doc_lens = []
        self._df = defaultdict(int)
        total_len = 0
        for ch in self._chunks:
            full_text = f"{ch.source} {ch.section} {ch.specialty} {ch.text} {' '.join(ch.red_flags)}"
            toks = tokenize_medical(full_text)
            tf = Counter(toks)
            self._doc_tokens.append(tf)
            dlen = len(toks)
            self._doc_lens.append(dlen)
            total_len += dlen
            for tok in tf:
                self._df[tok] += 1
        self._avgdl = (total_len / len(self._chunks)) if self._chunks else 1.0
        self._indexed_version = self.store.version

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        n_docs = len(self._chunks)
        scores = [0.0] * n_docs
        if not n_docs or not query_tokens:
            return scores
        for idx, tf in enumerate(self._doc_tokens):
            dlen = self._doc_lens[idx]
            score = 0.0
            for tok in query_tokens:
                freq = tf.get(tok, 0)
                if freq == 0:
                    continue
                df = self._df.get(tok, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dlen / self._avgdl))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            scores[idx] = score
        return scores

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        specialty: str | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_index()
        if not self._chunks:
            return []

        candidate_indices = [
            i
            for i, ch in enumerate(self._chunks)
            if not specialty or ch.specialty.lower() == specialty.lower()
        ]
        if not candidate_indices:
            return []

        q_tokens = tokenize_medical(query)
        bm25 = self._bm25_scores(q_tokens)
        bm25_ranked = sorted(candidate_indices, key=lambda i: bm25[i], reverse=True)

        rrf_scores: dict[int, float] = {i: 0.0 for i in candidate_indices}
        for rank, idx in enumerate(bm25_ranked, start=1):
            if bm25[idx] > 0:
                rrf_scores[idx] += 1.0 / (60.0 + rank)

        if self.embedder is not None and any(self._vectors[i] for i in candidate_indices):
            try:
                q_vec = self.embedder.embed_one(query)
                dense_sims = {
                    i: _cosine_sim(q_vec, self._vectors[i])
                    for i in candidate_indices
                    if self._vectors[i]
                }
                dense_ranked = sorted(dense_sims, key=lambda i: dense_sims[i], reverse=True)
                for rank, idx in enumerate(dense_ranked, start=1):
                    if dense_sims[idx] > 0:
                        rrf_scores[idx] += 1.0 / (60.0 + rank)
            except Exception:
                pass

        # Candidate pool for reranking
        q_set = set(q_tokens)
        pool: list[tuple[float, int]] = []
        for idx in candidate_indices:
            overlap = len(q_set & set(self._doc_tokens[idx].keys()))
            coverage = (overlap / len(q_set)) if q_set else 0.0
            base_score = rrf_scores[idx] + 0.05 * coverage + 0.001 * bm25[idx]
            if base_score > 0:
                pool.append((base_score, idx))
        pool.sort(key=lambda item: item[0], reverse=True)

        top_pool = pool[: max(top_k * 3, 15)]
        if self.reranker is not None and top_pool:
            try:
                docs = [self._chunks[idx].text for _, idx in top_pool]
                reranked_hits = self.reranker.rerank(query, docs, top_n=top_k)
                final_ordered = [
                    (score, top_pool[pos][1])
                    for pos, score in reranked_hits
                    if 0 <= pos < len(top_pool)
                ]
                if final_ordered:
                    top_pool = final_ordered
            except Exception:
                pass

        out: list[dict[str, Any]] = []
        for score, idx in top_pool[:top_k]:
            ch = self._chunks[idx]
            out.append(
                {
                    "chunk_id": ch.chunk_id,
                    "source": ch.source,
                    "section": ch.section,
                    "specialty": ch.specialty,
                    "evidence_level": ch.evidence_level,
                    "score": round(score, 6),
                    "snippet": ch.text,
                    "red_flags": list(ch.red_flags),
                }
            )
        return out
