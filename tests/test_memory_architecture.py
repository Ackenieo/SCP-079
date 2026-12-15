"""Contract tests for modular src/son/memory/ (store guards, provider lifecycle, manager, LightRAG)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from son.agent import AgentCore
from son.agent.auxiliary import AuxiliaryClient
from son.approval import WriteApprovalQueue
from son.config import LLMConfig, MemoryConfig, SonConfig
from son.llm import OpenAICompatClient
from son.memory import (
    DualZoneMemory,
    ENTRY_DELIMITER,
    LightRAGMemoryProvider,
    MemoryManager,
    MemoryProvider,
    RecallStatus,
    SoftMemoryStore,
    StuckCallGate,
    is_trivial_prompt,
    rewrite_recall_query,
)
from son.paths import get_son_home, scoped_home


class _RecordingProvider(MemoryProvider):
    def __init__(self, name: str = "fake_ext", *, fail_pre_compress: bool = False) -> None:
        self._name = name
        self.fail_pre_compress = fail_pre_compress
        self.initialized_home: Path | None = None
        self.prefetch_queries: list[str] = []
        self.synced_turns: list[tuple[str, str, Path]] = []
        self.pre_compress_calls: list[list[dict[str, Any]]] = []
        self.shutdown_called = False
        self._last_status: RecallStatus | None = None

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, session_id: str, *, son_home: Path, mode: Any, **kwargs: Any) -> None:
        del session_id, mode, kwargs
        self.initialized_home = son_home

    def system_prompt_block(self) -> str:
        return "[External Memory Static Hint]\nPrefer structured clinical summaries."

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        del session_id
        self.prefetch_queries.append(query)
        self._last_status = RecallStatus(provider_label=self._name, count=1)
        return f"Recalled note for: {query}"

    def last_recall_status(self) -> RecallStatus | None:
        return self._last_status

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        del session_id
        # Verify ContextVar son_home is preserved inside background thread
        self.synced_turns.append((user_content, assistant_content, get_son_home().resolve()))

    def on_pre_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "",
        require_checkpoint: bool = False,
    ) -> dict[str, Any]:
        del session_id, require_checkpoint
        self.pre_compress_calls.append(messages)
        if self.fail_pre_compress:
            raise RuntimeError("checkpoint backend unavailable")
        return {"ok": True, "provider": self._name, "saved": len(messages)}

    def shutdown(self) -> None:
        self.shutdown_called = True


def test_soft_store_delimiter_typography_match_batch_and_drift_guards(tmp_path: Path) -> None:
    store = SoftMemoryStore(tmp_path, memory_char_limit=220, user_char_limit=220)

    # 1. Canonical § delimiter write & typography-tolerant replace/remove
    r1 = store.add("memory", "User likes “concise” replies — bullet lists preferred")
    r2 = store.add("memory", "Timezone is Asia/Shanghai")
    assert r1["success"] is True and r2["success"] is True
    raw = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert ENTRY_DELIMITER in raw

    # Replace using straight quotes & ASCII hyphen against curly quotes & em-dash
    rep = store.replace("memory", '"concise" replies - bullet', "User likes concise Chinese bullet lists")
    assert rep["success"] is True and rep["replaced"] == 1
    assert any("Chinese bullet lists" in e for e in store.list_entries("memory"))

    # Ambiguous match refused cleanly
    store.add("memory", "Note alpha one")
    store.add("memory", "Note alpha two")
    amb = store.remove("memory", "Note alpha")
    assert amb["success"] is False and amb["failure_class"] == "ambiguous_match"

    # Batch operations under one lock
    batch = store.apply_operations(
        "user",
        [
            {"action": "add", "content": "Call owner Alex"},
            {"action": "add", "content": "Prefers metric units"},
            {"action": "replace", "old_text": "Alex", "content": "Call owner Dr. Alex"},
        ],
    )
    assert batch["success"] is True and batch["applied"] == 3
    assert "Call owner Dr. Alex" in store.list_entries("user")

    # 2. Legacy bullet list read compatibility
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "MEMORY.md").write_text("# Old\n\n- Entry one\n- Entry two\n", encoding="utf-8")
    legacy_store = SoftMemoryStore(legacy_dir, memory_char_limit=400)
    assert legacy_store.list_entries("memory") == ["Entry one", "Entry two"]

    # 3. External drift detection + .bak snapshot protection
    drift_dir = tmp_path / "drift"
    drift_dir.mkdir()
    original_drift = "Free-form external edit without delimiter. " * 20
    (drift_dir / "MEMORY.md").write_text(original_drift, encoding="utf-8")
    drift_store = SoftMemoryStore(drift_dir, memory_char_limit=200)
    drift_res = drift_store.add("memory", "New item")
    assert drift_res["success"] is False
    assert drift_res["failure_class"] == "drift"
    assert Path(drift_res["drift_backup"]).exists()
    assert (drift_dir / "MEMORY.md").read_text(encoding="utf-8") == original_drift

    # 4. Unreadable corrupt UTF-8 file refused rather than wiped
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "MEMORY.md").write_bytes(b"\xff\xfe\xfd\x80")
    corrupt_store = SoftMemoryStore(corrupt_dir, memory_char_limit=200)
    corrupt_res = corrupt_store.add("memory", "Safe item")
    assert corrupt_res["success"] is False
    assert corrupt_res["failure_class"] == "read_failed"
    assert (corrupt_dir / "MEMORY.md").read_bytes() == b"\xff\xfe\xfd\x80"


def test_clinical_ledger_integrity_and_tamper_detection(tmp_path: Path) -> None:
    with scoped_home(tmp_path / "home"):
        q = WriteApprovalQueue()
        mem = DualZoneMemory(mode="companion", approval_queue=q)
        p1 = mem.propose_clinical("allergies", "Penicillin")
        p2 = mem.propose_clinical("medications", "Metformin 500mg BID")
        mem.approve_clinical(p1["item_id"], confirmed_by="owner")
        mem.approve_clinical(p2["item_id"], confirmed_by="owner")

        ok, count = mem.verify_clinical_ledger()
        assert ok is True and count == 2

        # Tamper with stored ledger entry on disk
        doc = json.loads(mem.clinical.path.read_text(encoding="utf-8"))
        doc["ledger"][0]["value"] = "Tampered allergy"
        mem.clinical.path.write_text(json.dumps(doc), encoding="utf-8")
        ok_after, bad_idx = mem.verify_clinical_ledger()
        assert ok_after is False and bad_idx == 0


def test_memory_manager_lifecycle_caps_isolation_redaction_and_gate(tmp_path: Path) -> None:
    # Trivial prompt & query rewrite checks
    assert is_trivial_prompt("ok!") is True
    assert is_trivial_prompt("谢谢！") is True
    assert is_trivial_prompt("/status") is True
    assert is_trivial_prompt("Lepirudin 治疗 HIT 的剂量调整") is False
    rewritten = rewrite_recall_query(
        "这个药副作用是什么？",
        [{"role": "user", "content": "介绍一下来匹卢定（Lepirudin）"}],
    )
    assert "来匹卢定" in rewritten and "副作用" in rewritten

    # StuckCallGate trips when max_stuck calls are overdue and recovers after release
    gate = StuckCallGate(stall_seconds=0.01, max_stuck=2, probe_interval=60.0, max_inflight=4)
    t1 = gate.try_acquire()
    t2 = gate.try_acquire()
    assert t1 is not None and t2 is not None
    time.sleep(0.02)
    assert gate.try_acquire() is not None  # probe token allowed once
    assert gate.try_acquire() is None  # gate closed during probe_interval
    gate.release(t1, succeeded=True)
    gate.release(t2, succeeded=True)
    assert gate.snapshot()["open"] is False

    # data_synth hard gate forbids external provider
    with scoped_home(tmp_path / "synth_home"):
        dz_synth = DualZoneMemory(mode="data_synth")
        with pytest.raises(RuntimeError, match="data_synth"):
            MemoryManager(mode="data_synth", dual_zone=dz_synth, external_provider=_RecordingProvider())

    # Companion mode full lifecycle + single external provider cap + ContextVar + redaction + profile scope
    home_a = (tmp_path / "profile_a").resolve()
    home_b = (tmp_path / "profile_b").resolve()
    with scoped_home(home_a):
        ext = _RecordingProvider("ext1")
        dz = DualZoneMemory(mode="companion")
        mgr = MemoryManager(mode="companion", dual_zone=dz, external_provider=ext)
        with pytest.raises(ValueError, match="already registered"):
            mgr.register_external_provider(_RecordingProvider("ext2"))

        mgr.initialize("sess_a")
        assert ext.initialized_home == home_a
        assert "External Memory Static Hint" in mgr.system_prompt_block()

        # Trivial prompt skips prefetch
        assert mgr.prefetch("好的").context_block == ""
        assert ext.prefetch_queries == []

        # Real prompt runs prefetch with secret redaction
        out = mgr.prefetch("检查 key sk-1234567890abcdefghijklmnop 的配置")
        assert out.from_external is True
        assert "sk-1234567890" not in ext.prefetch_queries[0]
        assert mgr.describe_recall()

        # sync_turn preserves ContextVar son_home and scrubs secrets
        assert mgr.sync_turn("token sk-1234567890abcdefghijklmnop", "reply ok", wait=True) is True
        assert len(ext.synced_turns) == 1
        assert "sk-1234567890" not in ext.synced_turns[0][0]
        assert ext.synced_turns[0][2] == home_a

        # Cross-profile scope violation blocked
        with scoped_home(home_b):
            with pytest.raises(RuntimeError, match="profile scope violation"):
                mgr.prefetch("check cross profile")

        health = mgr.health_report()
        assert health["providers"]["builtin"]["ok"] is True
        assert health["providers"]["ext1"]["ok"] is True

        mgr.shutdown()
        assert ext.shutdown_called is True


def test_agent_core_memory_prefetch_pre_compress_checkpoint_and_frozen_prefix(tmp_path: Path) -> None:
    seen_requests: list[dict[str, Any]] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "已结合记忆为您整理。"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )

    def lightrag_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {
                    "entities": [{"entity_name": "Lepirudin", "description": "Direct thrombin inhibitor"}],
                    "chunks": [
                        {
                            "chunk_id": "chunk-hit-1",
                            "file_path": "pharmacology_core_digest.md",
                            "content": "Lepirudin is indicated for heparin-induced thrombocytopenia (HIT).",
                        }
                    ],
                },
            },
        )

    with scoped_home(tmp_path / "agent_mem_home"):
        rag_prov = LightRAGMemoryProvider(
            "http://127.0.0.1:9621",
            transport=httpx.MockTransport(lightrag_handler),
        )
        cfg = SonConfig(
            llm=LLMConfig(base_url="http://mock.local/v1", model="mock-m"),
            memory=MemoryConfig(strict_pre_compress=False),
        )
        llm_client = OpenAICompatClient(cfg.llm, transport=httpx.MockTransport(llm_handler))

        with AgentCore(
            cfg,
            llm_client=llm_client,
            auxiliary_client=AuxiliaryClient(None),
            external_memory_provider=rag_prov,
        ) as agent:
            frozen_before = agent.frozen_system_prompt
            res1 = agent.run_turn("请查一下 Lepirudin 在 HIT 中的应用")
            assert res1.final_response == "已结合记忆为您整理。"
            # External recall marks context tainted (ATK-06) without mutating frozen system prompt
            assert agent.context_tainted is True
            assert agent.frozen_system_prompt == frozen_before
            # Recalled context was injected into the turn's user message copy sent to LLM
            sent_user = seen_requests[0]["messages"][-1]["content"]
            assert "Recalled Memory Context" in sent_user
            assert "chunk-hit-1" in sent_user
            # Stored transcript keeps clean original user message
            assert "Recalled Memory Context" not in agent.messages[1]["content"]
            assert rag_prov.health()["ok"] is True

        # Fail-closed strict pre-compress checkpoint verification
        ext_fail = _RecordingProvider("strict_ext", fail_pre_compress=True)
        cfg_strict = SonConfig(
            llm=LLMConfig(base_url="http://mock.local/v1", model="mock-m"),
            memory=MemoryConfig(strict_pre_compress=True),
        )
        with AgentCore(
            cfg_strict,
            llm_client=OpenAICompatClient(cfg_strict.llm, transport=httpx.MockTransport(llm_handler)),
            auxiliary_client=AuxiliaryClient(None),
            external_memory_provider=ext_fail,
        ) as strict_agent:
            for idx in range(12):
                strict_agent.messages.append({"role": "user", "content": f"u{idx}"})
                strict_agent.messages.append({"role": "assistant", "content": f"a{idx}"})
            with pytest.raises(RuntimeError, match="Pre-compress memory checkpoint failed"):
                strict_agent.compact_history(keep_recent=4)
            assert len(ext_fail.pre_compress_calls) == 1
