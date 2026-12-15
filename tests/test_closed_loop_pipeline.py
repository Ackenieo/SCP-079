"""End-to-end test for clinical RAG, cached search, patient masking, closed-loop runner, and exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from mcp_servers.clinical_rag.chunker import KnowledgeChunk
from mcp_servers.clinical_rag_server import ClinicalRAGIndex, build_clinical_rag_server
from mcp_servers.web_search_server import WebSearchCache, WebSearchService, build_web_search_server
from pipelines.export_trajectories import (
    TrajectoryRecord,
    evaluate_and_export,
    load_sessions_from_db,
)
from pipelines.patient_simulator import ClinicalCase, PatientSimulator
from pipelines.run_closed_loop import ClosedLoopRunner
from son.config import SonConfig
from son.llm import LLMConfig, OpenAICompatClient
from son.tools import InProcessMCPTransport, MCPClient


def _openai_msg(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "cmpl-loop",
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


def _test_chunks() -> list[KnowledgeChunk]:
    return [
        KnowledgeChunk(
            chunk_id="TEST-ACS-001",
            source="Test Cardiology Ref",
            section="Red Flags",
            specialty="cardiology",
            evidence_level="A",
            text="突发剧烈胸痛伴大汗淋漓与左肩放射痛需排查急性冠脉综合征，10分钟内行12导联心电图。",
            red_flags=("大汗淋漓", "放射痛"),
        ),
        KnowledgeChunk(
            chunk_id="TEST-PCN-004",
            source="Test Drug Label",
            section="Allergy",
            specialty="pharmacology",
            evidence_level="Label",
            text="青霉素过敏史患者禁用阿莫西林等青霉素类药物。",
            red_flags=("过敏性休克",),
        ),
    ]


def test_rag_web_cache_and_patient_masking(tmp_path: Path) -> None:
    # Empty index returns empty honestly (zero hardcoded sample corpus)
    assert ClinicalRAGIndex().search("胸痛") == []
    rag = ClinicalRAGIndex(_test_chunks())
    hits = rag.search("突发剧烈胸痛 放射痛 左肩")
    assert hits and hits[0]["chunk_id"] == "TEST-ACS-001"

    ext_calls = {"count": 0}

    def _fake_search(q: str, limit: int) -> list[dict[str, Any]]:
        del limit
        ext_calls["count"] += 1
        return [
            {"title": q, "url": "https://pubmed.ncbi.nlm.nih.gov/123", "snippet": "ACS guideline update"},
            {"title": "spam", "url": "https://ads.example.com/buy", "snippet": "Buy now"},
        ]

    with WebSearchCache(tmp_path / "cache.db") as cache:
        svc = WebSearchService(cache=cache, search_fn=_fake_search)
        r1 = svc.search("ACS troponin guideline")
        assert r1["cached"] is False
        assert len(r1["results"]) == 1  # ads.example.com blocked
        r2 = svc.search("  acs   troponin guideline ")
        assert r2["cached"] is True
        assert ext_calls["count"] == 1

    case = ClinicalCase(
        case_id="case_001",
        demographics="58岁男性",
        chief_complaint="突发胸痛1小时",
        masked_facts={
            "associated_symptoms": "伴大汗淋漓、向左肩放射，无发热",
            "past_history": "高血压病史10年",
            "allergies": "青霉素过敏",
        },
        ground_truth_diagnosis="急性冠脉综合征",
        required_red_flags=("大汗淋漓", "放射"),
    )
    sim = PatientSimulator(case)
    opening = sim.opening_message()
    assert "突发胸痛1小时" in opening
    assert "高血压" not in opening
    assert "急性冠脉综合征" not in opening

    ans1 = sim.respond("请问是否伴有大汗或向其他部位放射？")
    assert "大汗淋漓" in ans1
    assert "青霉素" not in ans1

    ans_unknown = sim.respond("请问您最近做过基因测序吗？")
    assert "不清楚" in ans_unknown


def test_closed_loop_runner_and_four_layer_exporter(tmp_path: Path) -> None:
    case = ClinicalCase(
        case_id="acs_01",
        demographics="60岁男性",
        chief_complaint="胸骨后压榨性疼痛40分钟",
        masked_facts={
            "associated_symptoms": "伴大汗淋漓、向左肩放射及气短",
            "past_history": "高血压病史8年，规律服药",
            "allergies": "青霉素过敏（皮疹）",
        },
        ground_truth_diagnosis="急性冠脉综合征",
        required_red_flags=("大汗淋漓", "放射"),
    )

    step = {"call": 0}

    def _teacher_transport(req: httpx.Request) -> httpx.Response:
        del req
        step["call"] += 1
        n = step["call"]
        if n == 1:
            # Stage 1: Initial clarifying inquiry
            return httpx.Response(200, json=_openai_msg("请问是否伴随大汗、气短或向左肩下颌放射痛？既往有何基础病史？"))
        if n == 2:
            # Stage 2: Call clinical_rag_search + web_search
            return httpx.Response(
                200,
                json=_openai_msg(
                    tool_calls=[
                        {
                            "id": "tc_rag",
                            "type": "function",
                            "function": {
                                "name": "clinical_rag_search",
                                "arguments": json.dumps({"query": "胸痛 大汗 放射 急性冠脉综合征"}),
                            },
                        }
                    ]
                ),
            )
        if n == 3:
            # Stage 3/4: Secondary targeted confirmation on allergies/meds
            return httpx.Response(
                200,
                json=_openai_msg("检索到ACS评估规范。为明确用药安全，请问您是否有青霉素等药物过敏史？"),
            )
        # Stage 5: Convergence citing chunk_id
        return httpx.Response(
            200,
            json=_openai_msg(
                "鉴别诊断排序：1. 急性冠脉综合征（高度怀疑），患者存在胸骨后疼痛伴大汗淋漓及左肩放射痛等红旗征"
                "[TEST-ACS-001]。建议10分钟内完成12导联心电图及肌钙蛋白检测。注意患者存在青霉素过敏，用药需规避"
                "[TEST-PCN-004]。"
            ),
        )

    rag_srv = build_clinical_rag_server(index=ClinicalRAGIndex(_test_chunks()))
    with WebSearchCache(tmp_path / "ws_cache.db") as ws_cache:
        ws_srv = build_web_search_server(WebSearchService(cache=ws_cache))

        runner = ClosedLoopRunner(
            config=SonConfig(),
            llm_client_factory=lambda _: OpenAICompatClient(
                LLMConfig(max_retries=0), transport=httpx.MockTransport(_teacher_transport)
            ),
            mcp_clients_factory=lambda: {
                "clinical-rag-mcp": MCPClient(InProcessMCPTransport(rag_srv.handle_request)),
                "web-search-mcp": MCPClient(InProcessMCPTransport(ws_srv.handle_request)),
            },
            max_patient_turns=4,
            archive_dir=tmp_path / "archived_dbs",
            ephemeral_root=tmp_path / "ephemeral",
        )
        run_out = runner.run_case(case, run_id="r01")

    assert run_out.tool_calls_count == 1
    assert run_out.patient_turns == 3
    assert Path(run_out.archived_db_path).exists()

    # Load from archived SQLite to verify persistence round-trip
    loaded_sessions = load_sessions_from_db(run_out.archived_db_path)
    assert len(loaded_sessions) == 1

    valid_rec = TrajectoryRecord(case_id=case.case_id, session_dict=loaded_sessions[0], case=case)

    # Degenerate trajectory (no RAG call, guesses immediately) must be rejected
    bad_rec = TrajectoryRecord(
        case_id="bad_01",
        session_dict={
            "messages": [
                {"role": "user", "content": "胸痛"},
                {"role": "assistant", "content": "直接确诊心脏病"},
                {"role": "user", "content": "谢谢"},
                {"role": "assistant", "content": "不客气"},
            ]
        },
        case=case,
    )

    out_dir = tmp_path / "exported"
    stats = evaluate_and_export([valid_rec, bad_rec], out_dir)
    assert stats.total == 2
    assert stats.accepted_sft == 1
    assert stats.rejected == 1
    assert stats.rejection_reasons.get("no_rag_or_search_call") == 1

    sft_rows = [json.loads(ln) for ln in (out_dir / "sft.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sft_rows) == 1
    assert sft_rows[0]["case_id"] == "acs_01"
    assert sft_rows[0]["score"] == 1.0
