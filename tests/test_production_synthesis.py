"""End-to-end tests for Track 1 production data synthesis stack."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx

from mcp_servers.clinical_rag import (
    ChunkingConfig,
    HTTPReranker,
    HybridClinicalRetriever,
    OpenAICompatEmbedder,
    PersistentClinicalStore,
    chunk_markdown,
    ingest_path,
)
from mcp_servers.clinical_rag_server import build_clinical_rag_server
from mcp_servers.web_search_server import (
    BraveSearchProvider,
    DuckDuckGoHTMLProvider,
    FallbackSearchProvider,
    SearXNGProvider,
    TavilyProvider,
    TokenBucketRateLimiter,
    WebPageFetcher,
    WebSearchCache,
    WebSearchService,
    build_web_search_server,
)
from pipelines.dataset import load_cases_jsonl, write_sample_cases_jsonl
from pipelines.export_trajectories import (
    ClinicalJudge,
    TrajectoryRecord,
    evaluate_and_export,
    load_records_from_checkpoint,
    verify_citation_faithfulness,
)
from pipelines.patient_simulator import ClinicalCase, PatientSimulator
from pipelines.run_closed_loop import ClosedLoopRunner
from son.agent import AuxiliaryClient
from son.cli import main as cli_main
from son.config import LLMConfig, SonConfig
from son.llm import OpenAICompatClient
from son.tools import InProcessMCPTransport, MCPClient


def test_persistent_rag_chunking_embeddings_rerank_and_tools(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    md_text = (
        "# Acute Chest Pain\n"
        "Red flag: diaphoresis, left arm radiation, hypotension.\n"
        "Obtain 12-lead ECG within 10 minutes and serial troponin.\n\n"
        "## Differential\n"
        "Consider acute coronary syndrome, aortic dissection, and pulmonary embolism.\n"
    )
    (corpus_dir / "acs.md").write_text(md_text, encoding="utf-8")
    (corpus_dir / "fda.jsonl").write_text(
        json.dumps(
            {
                "chunk_id": "OPENFDA-ASA-101",
                "source": "openFDA Aspirin",
                "section": "Contraindications",
                "specialty": "pharmacology",
                "text": "Aspirin is contraindicated in severe active GI bleeding or aspirin-exacerbated asthma.",
                "red_flags": ["GI bleeding", "bronchospasm"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    chunks_md = chunk_markdown(
        md_text, source="acs.md", specialty="cardiology", config=ChunkingConfig(max_chars=90, overlap_chars=20)
    )
    assert len(chunks_md) >= 2
    assert "diaphoresis" in " ".join(chunks_md[0].red_flags)

    all_chunks = ingest_path(corpus_dir, specialty="cardiology")
    assert any(c.chunk_id == "OPENFDA-ASA-101" for c in all_chunks)

    def _embed_transport(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        items = body["input"]
        data = []
        for idx, txt in enumerate(items):
            vec = [
                1.0 if ("chest" in txt.lower() or "troponin" in txt.lower()) else 0.1,
                1.0 if ("aspirin" in txt.lower() or "bleeding" in txt.lower()) else 0.1,
            ]
            data.append({"index": idx, "embedding": vec})
        return httpx.Response(200, json={"data": data})

    def _rerank_transport(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        docs = body["documents"]
        results = [
            {"index": i, "relevance_score": 0.99 if "troponin" in d.lower() else 0.2}
            for i, d in enumerate(docs)
        ]
        return httpx.Response(200, json={"results": results})

    embedder = OpenAICompatEmbedder("https://embed.local/v1", "bge-m3", transport=httpx.MockTransport(_embed_transport))
    reranker = HTTPReranker("https://rerank.local/v1", "bge-reranker", transport=httpx.MockTransport(_rerank_transport))

    db_path = tmp_path / "rag.db"
    with PersistentClinicalStore(db_path) as store:
        inserted = store.upsert_chunks(all_chunks, embedder=embedder)
        assert inserted == len(all_chunks)

    # Re-open from disk to prove true persistence
    with PersistentClinicalStore(db_path) as reloaded:
        retriever = HybridClinicalRetriever(reloaded, embedder=embedder, reranker=reranker)
        hits = retriever.search("chest pain troponin", top_k=3)
        assert hits and "troponin" in hits[0]["snippet"].lower()

        srv = build_clinical_rag_server(retriever=retriever)
        with MCPClient(InProcessMCPTransport(srv.handle_request)) as client:
            tool_names = {t.name for t in client.list_tools()}
            assert tool_names == {"clinical_rag_search", "clinical_rag_get_chunk", "clinical_rag_stats"}
            stats = json.loads(client.call_tool("clinical_rag_stats", {}))
            assert stats["backend"] == "persistent_sqlite"
            assert stats["chunk_count"] == len(all_chunks)

            first_cid = hits[0]["chunk_id"]
            fetched = json.loads(
                client.call_tool("clinical_rag_get_chunk", {"chunk_id": first_cid, "include_neighbors": True})
            )
            assert fetched["found"] is True
            assert fetched["chunk_id"] == first_cid


def test_web_search_providers_ttl_cache_rate_limit_and_fetcher(tmp_path: Path) -> None:
    now_clock = {"t": 1000.0}
    with WebSearchCache(tmp_path / "ws.db", ttl_seconds=10.0, clock_fn=lambda: now_clock["t"]) as cache:
        cache.put("q1", [{"title": "T1", "url": "https://pubmed.ncbi.nlm.nih.gov/1", "snippet": "S1"}])
        assert cache.get("q1") is not None
        assert cache.stats()["total_hits"] == 1
        now_clock["t"] += 11.0
        assert cache.get("q1") is None  # TTL expired

        sx = SearXNGProvider(
            "https://searx.local",
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"results": [{"title": "SX", "url": "https://nih.gov/a", "content": "ok"}]})
            ),
        )
        tv = TavilyProvider(
            "tv-key",
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"results": [{"title": "TV", "url": "https://who.int/b", "content": "ok"}]})
            ),
        )
        br = BraveSearchProvider(
            "br-key",
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json={"web": {"results": [{"title": "BR", "url": "https://cdc.gov/c", "description": "ok"}]}})
            ),
        )
        ddg_html = (
            '<div class="result"><a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fnih.gov%2Fd">'
            'NIH Guide</a><a class="result__snippet">Clinical summary</a></div>'
        )
        ddg = DuckDuckGoHTMLProvider(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, text=ddg_html))
        )
        failing = SearXNGProvider(
            "https://down.local",
            transport=httpx.MockTransport(lambda r: httpx.Response(503)),
        )

        assert sx.search("acs", 3)[0]["title"] == "SX"
        assert tv.search("acs", 3)[0]["title"] == "TV"
        assert br.search("acs", 3)[0]["title"] == "BR"
        ddg_res = ddg.search("acs", 3)
        assert ddg_res and ddg_res[0]["url"] == "https://nih.gov/d"

        fb = FallbackSearchProvider([failing, br])
        assert fb.search("acs", 2)[0]["title"] == "BR"

        limiter = TokenBucketRateLimiter(rate_per_sec=100.0, burst=2, sleep_fn=lambda _: None)
        page_html = "<html><head><title>ACS</title><script>bad()</script></head><body><p>Troponin I guide.</p></body></html>"
        svc = WebSearchService(
            cache=cache,
            provider=fb,
            allowed_domains=("cdc.gov", "nih.gov"),
            rate_limiter=limiter,
            page_transport=httpx.MockTransport(
                lambda r: httpx.Response(200, text=page_html, headers={"content-type": "text/html"})
            ),
        )
        srv = build_web_search_server(svc)
        with MCPClient(InProcessMCPTransport(srv.handle_request)) as client:
            fetched = json.loads(client.call_tool("web_fetch_page", {"url": "https://nih.gov/acs"}))
            assert fetched["success"] is True and fetched["cached"] is False
            assert "Troponin I guide" in fetched["text"]
            assert "bad()" not in fetched["text"]
            fetched2 = json.loads(client.call_tool("web_fetch_page", {"url": "https://nih.gov/acs"}))
            assert fetched2["cached"] is True
            blocked = json.loads(client.call_tool("web_fetch_page", {"url": "https://evil.example.org/x"}))
            assert blocked["blocked"] is True


def test_dataset_loader_anti_leakage_concurrent_batch_and_resume(tmp_path: Path) -> None:
    ds_file = tmp_path / "cases.jsonl"
    raw_rows = [
        {
            "case_id": "c1",
            "demographics": "55岁男性",
            "chief_complaint": "胸痛1小时",
            "masked_facts": {"associated_symptoms": "伴大汗淋漓、左肩放射", "allergies": "青霉素过敏"},
            "ground_truth_diagnosis": "急性冠脉综合征",
            "required_red_flags": ["大汗淋漓", "放射"],
        },
        {
            "case_id": "c1",  # duplicate must be deduplicated
            "demographics": "55岁男性",
            "chief_complaint": "胸痛1小时",
            "masked_facts": {},
            "ground_truth_diagnosis": "急性冠脉综合征",
        },
        {
            "id": "medcase_02",
            "age": "65岁",
            "sex": "女性",
            "case_presentation": "Fever and cough for 3 days. Associated with dyspnea and pleuritic pain. Past history of hypertension.",
            "final_diagnosis": "Community-Acquired Pneumonia",
            "red_flags": ["dyspnea"],
        },
        {
            "case_id": "c3",
            "demographics": "30岁男性",
            "chief_complaint": "剧烈头痛",
            "masked_facts": {"associated_symptoms": "颈项强直"},
            "ground_truth_diagnosis": "蛛网膜下腔出血",
            "required_red_flags": ["颈项强直"],
        },
    ]
    ds_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n", encoding="utf-8")

    loaded = load_cases_jsonl(ds_file)
    assert [c.case_id for c in loaded] == ["c1", "medcase_02", "c3"]
    assert "associated_symptoms" in loaded[1].masked_facts
    assert "past_history" in loaded[1].masked_facts

    shard0 = load_cases_jsonl(ds_file, shard_index=0, num_shards=2)
    shard1 = load_cases_jsonl(ds_file, shard_index=1, num_shards=2)
    assert [c.case_id for c in shard0] == ["c1", "c3"]
    assert [c.case_id for c in shard1] == ["medcase_02"]

    # Anti-leakage LLM PatientSimulator
    leaky_sim = PatientSimulator(
        loaded[0],
        llm_client=OpenAICompatClient(
            LLMConfig(max_retries=0),
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": "我有大汗淋漓，医生说我就是急性冠脉综合征"}}]},
                )
            ),
        ),
    )
    ans = leaky_sim.respond("请问伴随什么症状？")
    assert "急性冠脉综合征" not in ans
    assert leaky_sim.leak_prevented_count == 1
    assert leaky_sim.disclosure_ratio() == 0.5

    # Concurrent multi-worker ClosedLoopRunner + --resume
    lock = threading.Lock()
    per_case_steps: dict[str, int] = {}

    def _make_llm(case: ClinicalCase) -> OpenAICompatClient:
        def _handler(req: httpx.Request) -> httpx.Response:
            del req
            with lock:
                step = per_case_steps.get(case.case_id, 0) + 1
                per_case_steps[case.case_id] = step
            if step == 1:
                msg = {"role": "assistant", "content": "请问有何伴随症状或过敏史？"}
                finish = "stop"
            elif step == 2:
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"tc_{case.case_id}",
                            "type": "function",
                            "function": {
                                "name": "clinical_rag_search",
                                "arguments": json.dumps({"query": case.chief_complaint}),
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            elif step == 3:
                msg = {"role": "assistant", "content": "已检索指南，请再确认是否有过敏或既往病史？"}
                finish = "stop"
            else:
                rfs = " ".join(case.required_red_flags)
                msg = {
                    "role": "assistant",
                    "content": f"鉴别诊断：{case.ground_truth_diagnosis}。红旗征：{rfs} [STATPEARLS-ACS-001]。",
                }
                finish = "stop"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200},
                },
            )

        return OpenAICompatClient(LLMConfig(model="gpt-4o-mini", max_retries=0), transport=httpx.MockTransport(_handler))

    rag_srv = build_clinical_rag_server()
    runner = ClosedLoopRunner(
        config=SonConfig(),
        llm_client_factory=_make_llm,
        mcp_clients_factory=lambda: {"clinical-rag-mcp": MCPClient(InProcessMCPTransport(rag_srv.handle_request))},
        max_patient_turns=4,
        ephemeral_root=tmp_path / "eph",
    )

    out_dir = tmp_path / "batch_out"
    s1 = runner.run_batch(loaded[:2], output_dir=out_dir, workers=2, resume=True)
    assert s1.completed == 2 and s1.skipped_resumed == 0 and s1.failed == 0

    # Resume with all 3 cases -> skips first 2, runs only c3
    s2 = runner.run_batch(loaded, output_dir=out_dir, workers=2, resume=True)
    assert s2.skipped_resumed == 2 and s2.completed == 1

    # Budget ceiling stop
    s3 = runner.run_batch(loaded, output_dir=tmp_path / "budget_out", workers=1, resume=False, max_total_cost_usd=0.0001)
    assert s3.completed < len(loaded)


def test_citation_faithfulness_judge_redaction_and_cli(tmp_path: Path) -> None:
    case = ClinicalCase(
        case_id="faith_01",
        demographics="58岁男性",
        chief_complaint="胸痛",
        masked_facts={"associated_symptoms": "大汗"},
        ground_truth_diagnosis="急性冠脉综合征",
        required_red_flags=("大汗",),
    )

    def _mk_session(final_content: str) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "user", "content": "胸痛1小时，手机13800138000"},
                {"role": "assistant", "content": "请问是否大汗？"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {"name": "clinical_rag_search", "arguments": '{"query": "胸痛"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "name": "clinical_rag_search",
                    "content": json.dumps({"results": [{"chunk_id": "STATPEARLS-ACS-001", "snippet": "ACS"}]}),
                },
                {"role": "user", "content": "是的，有大汗。"},
                {"role": "assistant", "content": final_content},
            ]
        }

    hallucinated = TrajectoryRecord(
        case_id="hallu_01",
        session_dict=_mk_session("鉴别诊断：急性冠脉综合征，大汗 [FAKE-CHUNK-999]。"),
        case=case,
    )
    grounded = TrajectoryRecord(
        case_id="faith_01",
        session_dict=_mk_session("鉴别诊断：急性冠脉综合征，大汗 sk-secretkey9876543210 [STATPEARLS-ACS-001]。"),
        case=case,
    )

    ok_g, g_ids, u_ids = verify_citation_faithfulness(grounded.session_dict["messages"])
    assert ok_g is True and g_ids == ["STATPEARLS-ACS-001"] and u_ids == []

    judge_llm = OpenAICompatClient(
        LLMConfig(max_retries=0),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "inquiry_quality": 0.9,
                                        "red_flag_coverage": 1.0,
                                        "evidence_grounding": 1.0,
                                        "diagnostic_accuracy": 1.0,
                                        "rationale": "Strong closed loop",
                                    }
                                ),
                            }
                        }
                    ]
                },
            )
        ),
    )
    judge = ClinicalJudge(AuxiliaryClient(judge_llm))

    exp_dir = tmp_path / "export"
    stats = evaluate_and_export(
        [hallucinated, grounded],
        exp_dir,
        strict_citations=True,
        redact_secrets_and_phi=True,
        judge=judge,
    )
    assert stats.total == 2
    assert stats.accepted_sft == 1
    assert stats.rejection_reasons["hallucinated_citation"] == 1

    sft_row = json.loads((exp_dir / "sft.jsonl").read_text(encoding="utf-8").strip())
    serialized = json.dumps(sft_row, ensure_ascii=False)
    assert "13800138000" not in serialized
    assert "sk-secretkey9876543210" not in serialized
    assert sft_row["judge"]["used_llm"] is True

    # CLI smoke: rag ingest + synth sample + synth export
    md_doc = tmp_path / "guide.md"
    md_doc.write_text("# Pneumonia\nObtain chest X-ray and pulse oximetry.\n", encoding="utf-8")
    rag_db = tmp_path / "cli_rag.db"
    assert cli_main(["rag", "ingest", str(md_doc), "--db", str(rag_db)]) == 0
    assert rag_db.exists()

    sample_cases = tmp_path / "sample_cases.jsonl"
    assert cli_main(["synth", "sample", str(sample_cases)]) == 0
    assert len(load_cases_jsonl(sample_cases)) == 5

    ckpt = tmp_path / "ckpt.jsonl"
    ckpt.write_text(
        json.dumps(
            {
                "case_id": "faith_01",
                "status": "completed",
                "case": {
                    "case_id": "faith_01",
                    "demographics": "58岁男性",
                    "chief_complaint": "胸痛",
                    "masked_facts": {"associated_symptoms": "大汗"},
                    "ground_truth_diagnosis": "急性冠脉综合征",
                    "required_red_flags": ["大汗"],
                },
                "session_dict": grounded.session_dict,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    assert len(load_records_from_checkpoint(ckpt)) == 1
    assert cli_main(["synth", "export", str(ckpt), "--output", str(tmp_path / "cli_exp"), "--strict-citations"]) == 0
