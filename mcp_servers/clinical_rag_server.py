"""Local clinical hybrid RAG MCP server (BM25 + Dense + RRF + Reranker + Persistent SQLite)."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from mcp_servers.clinical_rag.chunker import KnowledgeChunk, ingest_path, tokenize_medical
from mcp_servers.clinical_rag.clients import HTTPReranker, OpenAICompatEmbedder
from mcp_servers.clinical_rag.store import HybridClinicalRetriever, PersistentClinicalStore
from mcp_servers.protocol import MCPServer, MCPTool


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


SAMPLE_CLINICAL_CORPUS: tuple[KnowledgeChunk, ...] = (
    KnowledgeChunk(
        chunk_id="STATPEARLS-ACS-001",
        source="StatPearls: Acute Coronary Syndrome",
        section="Evaluation & Red Flags",
        specialty="cardiology",
        evidence_level="Guideline-Level A",
        text=(
            "胸痛 / Acute chest pain radiating to the left arm, jaw, or back with diaphoresis, "
            "dyspnea, or nausea requires immediate rule-out of acute coronary syndrome (ACS / 急性冠脉综合征), "
            "aortic dissection, and pulmonary embolism. Obtain 12-lead ECG within 10 minutes and serial troponin."
        ),
        red_flags=("放射痛至左肩/下颌", "大汗淋漓", "呼吸困难", "低血压或晕厥", "ECG ST段抬高"),
    ),
    KnowledgeChunk(
        chunk_id="GUIDELINE-CAP-002",
        source="IDSA/ATS Community-Acquired Pneumonia Guideline",
        section="Diagnosis & Severity",
        specialty="pulmonology",
        evidence_level="Guideline-Level A",
        text=(
            "社区获得性肺炎 (CAP) 典型表现为发热、咳嗽、咳痰及胸膜性胸痛，肺部听诊可闻及湿啰音。"
            "需排查呼吸频率>=30次/分、SpO2<90%、意识模糊或低血压等重症红旗征，并行胸片/胸部CT及血常规评估。"
        ),
        red_flags=("SpO2 < 90%", "呼吸急促 >= 30/min", "意识改变", "感染性休克"),
    ),
    KnowledgeChunk(
        chunk_id="STATPEARLS-APP-003",
        source="StatPearls: Acute Appendicitis",
        section="Differential & Alvarado Score",
        specialty="surgery",
        evidence_level="Guideline-Level B",
        text=(
            "急性阑尾炎 (Acute Appendicitis) 典型症状为转移性右下腹痛（脐周痛转移至McBurney点）、"
            "伴恶心呕吐及低热，查体可见右下腹压痛及反跳痛。育龄期女性必须同时排除宫外孕及卵巢囊肿蒂扭转。"
        ),
        red_flags=("板状腹/弥漫性腹膜炎", "持续高热寒战", "育龄女性停经伴休克(宫外孕)"),
    ),
    KnowledgeChunk(
        chunk_id="OPENFDA-PCN-004",
        source="openFDA Drug Label: Beta-Lactam Antibiotics",
        section="Contraindications & Allergies",
        specialty="pharmacology",
        evidence_level="Regulatory Label",
        text=(
            "青霉素过敏史 (Penicillin allergy / anaphylaxis) 患者禁用阿莫西林、氨苄西林等青霉素类药物；"
            "用药前必须核查既往皮疹、喉头水肿或过敏性休克史，必要时选用大环内酯类或呼吸喹诺酮类替代并核查QT间期禁忌。"
        ),
        red_flags=("过敏性休克史", "喉头水肿/呼吸困难", "严重皮肤大疱反应(SJS/TEN)"),
    ),
    KnowledgeChunk(
        chunk_id="GUIDELINE-SAH-005",
        source="AHA/ASA Subarachnoid Hemorrhage Guideline",
        section="Thunderclap Headache",
        specialty="neurology",
        evidence_level="Guideline-Level A",
        text=(
            "突发剧烈“雷击样头痛” (Thunderclap headache) 达高峰时间<1分钟，伴颈项强直、畏光、呕吐或局灶神经缺损，"
            "高度警惕蛛网膜下腔出血 (SAH)，应立即行急诊头颅CT平扫。"
        ),
        red_flags=("1分钟内达高峰剧烈头痛", "颈项强直", "意识障碍或抽搐", "局灶神经体征"),
    ),
)


class ClinicalRAGIndex:
    """In-memory hybrid BM25 + optional Dense embedding index (kept for fast smoke/compat)."""

    def __init__(
        self,
        chunks: tuple[KnowledgeChunk, ...] | list[KnowledgeChunk] = SAMPLE_CLINICAL_CORPUS,
        *,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embed_fn = embed_fn
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: dict[str, int] = defaultdict(int)
        self._dense_vecs: list[list[float]] = []
        self._avgdl = 1.0
        self._build_index()

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> ClinicalRAGIndex:
        return cls(ingest_path(path), embed_fn=embed_fn)

    def _build_index(self) -> None:
        total_len = 0
        for ch in self.chunks:
            full_text = f"{ch.source} {ch.section} {ch.specialty} {ch.text} {' '.join(ch.red_flags)}"
            toks = tokenize_medical(full_text)
            tf = Counter(toks)
            self._doc_tokens.append(tf)
            dlen = len(toks)
            self._doc_lens.append(dlen)
            total_len += dlen
            for tok in tf:
                self._df[tok] += 1
            if self.embed_fn is not None:
                self._dense_vecs.append(self.embed_fn(full_text))
        self._avgdl = (total_len / len(self.chunks)) if self.chunks else 1.0

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        n_docs = len(self.chunks)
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

    def get_chunk(self, chunk_id: str) -> KnowledgeChunk | None:
        for ch in self.chunks:
            if ch.chunk_id == chunk_id:
                return ch
        return None

    def list_specialties(self) -> list[str]:
        return sorted({ch.specialty for ch in self.chunks})

    def count_chunks(self) -> int:
        return len(self.chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        specialty: str | None = None,
    ) -> list[dict[str, Any]]:
        q_tokens = tokenize_medical(query)
        bm25 = self._bm25_scores(q_tokens)

        candidate_indices = [
            i
            for i, ch in enumerate(self.chunks)
            if not specialty or ch.specialty.lower() == specialty.lower()
        ]
        if not candidate_indices:
            return []

        bm25_ranked = sorted(candidate_indices, key=lambda i: bm25[i], reverse=True)
        rrf_scores: dict[int, float] = {i: 0.0 for i in candidate_indices}
        for rank, idx in enumerate(bm25_ranked, start=1):
            if bm25[idx] > 0:
                rrf_scores[idx] += 1.0 / (60.0 + rank)

        if self.embed_fn is not None and self._dense_vecs:
            q_vec = self.embed_fn(query)
            dense_sims = {i: _cosine_sim(q_vec, self._dense_vecs[i]) for i in candidate_indices}
            dense_ranked = sorted(candidate_indices, key=lambda i: dense_sims[i], reverse=True)
            for rank, idx in enumerate(dense_ranked, start=1):
                if dense_sims[idx] > 0:
                    rrf_scores[idx] += 1.0 / (60.0 + rank)

        q_set = set(q_tokens)
        reranked: list[tuple[float, int]] = []
        for idx in candidate_indices:
            overlap = len(q_set & set(self._doc_tokens[idx].keys()))
            coverage = (overlap / len(q_set)) if q_set else 0.0
            final_score = rrf_scores[idx] + 0.05 * coverage + 0.001 * bm25[idx]
            if final_score > 0:
                reranked.append((final_score, idx))

        reranked.sort(key=lambda item: item[0], reverse=True)
        out: list[dict[str, Any]] = []
        for score, idx in reranked[:top_k]:
            ch = self.chunks[idx]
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


def build_clinical_rag_server(
    index: ClinicalRAGIndex | None = None,
    *,
    retriever: HybridClinicalRetriever | None = None,
    extended_tools: bool | None = None,
) -> MCPServer:
    backend = retriever if retriever is not None else (index or ClinicalRAGIndex())
    enable_extended = (retriever is not None) if extended_tools is None else extended_tools
    server = MCPServer("clinical-rag-mcp")

    def _search_handler(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        top_k = int(args.get("top_k", 5))
        specialty = args.get("specialty")
        return {
            "query": query,
            "results": backend.search(query, top_k=top_k, specialty=specialty),
        }

    def _get_chunk_handler(args: dict[str, Any]) -> dict[str, Any]:
        cid = str(args.get("chunk_id", "")).strip()
        include_neighbors = bool(args.get("include_neighbors", False))
        if isinstance(backend, HybridClinicalRetriever):
            ch = backend.store.get_chunk(cid)
            if ch is None:
                return {"found": False, "chunk_id": cid}
            out: dict[str, Any] = {
                "found": True,
                "chunk_id": ch.chunk_id,
                "source": ch.source,
                "section": ch.section,
                "specialty": ch.specialty,
                "evidence_level": ch.evidence_level,
                "text": ch.text,
                "red_flags": list(ch.red_flags),
            }
            if include_neighbors:
                out["neighbors"] = [
                    {"chunk_id": n.chunk_id, "section": n.section, "text": n.text}
                    for n in backend.store.get_neighbor_chunks(cid)
                ]
            return out

        ch = backend.get_chunk(cid)
        if ch is None:
            return {"found": False, "chunk_id": cid}
        return {
            "found": True,
            "chunk_id": ch.chunk_id,
            "source": ch.source,
            "section": ch.section,
            "specialty": ch.specialty,
            "evidence_level": ch.evidence_level,
            "text": ch.text,
            "red_flags": list(ch.red_flags),
        }

    def _stats_handler(args: dict[str, Any]) -> dict[str, Any]:
        del args
        if isinstance(backend, HybridClinicalRetriever):
            return {
                "backend": "persistent_sqlite",
                "chunk_count": backend.store.count_chunks(),
                "specialties": backend.store.list_specialties(),
                "has_embedder": backend.embedder is not None,
                "has_reranker": backend.reranker is not None,
            }
        return {
            "backend": "in_memory",
            "chunk_count": backend.count_chunks(),
            "specialties": backend.list_specialties(),
            "has_embedder": backend.embed_fn is not None,
            "has_reranker": False,
        }

    server.register_tool(
        MCPTool(
            name="clinical_rag_search",
            description=(
                "Hybrid BM25+Dense clinical knowledge retrieval returning structured "
                "evidence snippets with chunk_id citations and red_flags."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "specialty": {"type": "string"},
                },
                "required": ["query"],
            },
            handler=_search_handler,
        )
    )
    if enable_extended:
        server.register_tool(
            MCPTool(
                name="clinical_rag_get_chunk",
                description="Fetch a full clinical knowledge chunk (and optional neighboring sections) by chunk_id.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "include_neighbors": {"type": "boolean"},
                    },
                    "required": ["chunk_id"],
                },
                handler=_get_chunk_handler,
            )
        )
        server.register_tool(
            MCPTool(
                name="clinical_rag_stats",
                description="Inspect clinical RAG corpus statistics and available specialties.",
                input_schema={"type": "object", "properties": {}},
                handler=_stats_handler,
            )
        )
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="clinical-rag-mcp server")
    parser.add_argument("--db", help="SQLite DB path for PersistentClinicalStore")
    parser.add_argument("--ingest", help="Optional corpus file or directory to ingest before serving")
    parser.add_argument("--embed-url", help="OpenAI-compatible /embeddings base URL")
    parser.add_argument("--embed-model", default="bge-m3")
    parser.add_argument("--rerank-url", help="Reranker /rerank base URL")
    parser.add_argument("--rerank-model", default="bge-reranker-v2-m3")
    args = parser.parse_args(argv)

    if args.db:
        embedder = OpenAICompatEmbedder(args.embed_url, args.embed_model) if args.embed_url else None
        reranker = HTTPReranker(args.rerank_url, args.rerank_model) if args.rerank_url else None
        with PersistentClinicalStore(args.db) as store:
            if args.ingest:
                store.upsert_chunks(ingest_path(args.ingest), embedder=embedder)
            elif store.count_chunks() == 0:
                store.upsert_chunks(SAMPLE_CLINICAL_CORPUS, embedder=embedder)
            retriever = HybridClinicalRetriever(store, embedder=embedder, reranker=reranker)
            build_clinical_rag_server(retriever=retriever).serve_stdio()
        return 0

    build_clinical_rag_server().serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
