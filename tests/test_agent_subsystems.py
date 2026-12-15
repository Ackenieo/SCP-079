"""Contract tests for agent budget, prompt/cache, context engine, guardrails, redaction, checkpoints, verify."""

from __future__ import annotations

import json
import time
from pathlib import Path

from son.agent import (
    CheckpointManager,
    ContextCompressor,
    Deadline,
    EmergencyStop,
    FileSafetyGuard,
    InterruptController,
    IterationBudget,
    LoopCapConfig,
    PromptAssembler,
    PromptCacheTracker,
    RepetitionGuard,
    SubdirectoryHintCollector,
    ToolLoopGuardrail,
    VerificationCheck,
    VerificationRunner,
    VerificationStopGate,
    diverged_at,
    prune_old_tool_results,
    redact_text,
    redact_trajectory_messages,
    repair_transcript,
    request_pieces,
)
from son.paths import scoped_home


def test_budget_deadline_interrupt_and_estop(tmp_path: Path) -> None:
    budget = IterationBudget(max_total=2, warning_ratio=0.5)
    assert budget.consume() is True
    assert budget.should_warn() is True
    budget.refund()
    assert budget.used == 0
    assert budget.consume() is True
    assert budget.consume() is True
    assert budget.consume() is False
    assert budget.use_grace_call() is True
    assert budget.use_grace_call() is False

    dl = Deadline(0.05)
    assert dl.clamp_timeout(10.0) <= 0.05
    time.sleep(0.06)
    assert dl.expired is True

    ic = InterruptController()
    ic.push_steer("focus on allergies")
    assert ic.drain_steers() == ["focus on allergies"]
    assert ic.drain_steers() == []
    ic.request_interrupt()
    assert ic.is_interrupted is True

    with scoped_home(tmp_path / "estop_home"):
        estop = EmergencyStop()
        assert estop.is_active() is False
        estop.activate("operator halt")
        assert estop.is_active() is True
        assert "operator halt" in estop.reason()
        estop.clear()
        assert estop.is_active() is False


def test_prompt_builder_subdir_hints_and_cache_divergence(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sub = ws / "clinical" / "cardio"
    sub.mkdir(parents=True)
    (ws / "AGENTS.md").write_text("Workspace rule: always verify red flags.", encoding="utf-8")
    (sub / "AGENTS.md").write_text("Cardio rule: obtain 12-lead ECG within 10 min.", encoding="utf-8")
    target = sub / "note.txt"
    target.write_text("sample", encoding="utf-8")

    # Outside workspace file must be ignored
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    assembler = PromptAssembler()
    frozen = assembler.assemble("Base system", workspace_dir=ws, mode="companion")
    assert "Workspace rule" in frozen

    collector = SubdirectoryHintCollector()
    hint1 = collector.collect_for_path(target, ws)
    assert "Cardio rule" in hint1
    assert collector.collect_for_path(target, ws) == ""  # deduplicated
    assert collector.collect_for_path(outside, ws) == ""

    # Prompt cache tracking
    tracker = PromptCacheTracker()
    m1 = [{"role": "system", "content": frozen}, {"role": "user", "content": "hi"}]
    m2 = [
        {"role": "system", "content": frozen, "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": "hello"},
    ]
    assert tracker.observe_request(model="gpt-4o-mini", tools=None, messages=m1) == "unknown"
    assert tracker.observe_request(model="gpt-4o-mini", tools=None, messages=m2) == "none"

    m3 = [{"role": "system", "content": frozen + " mutated"}, {"role": "user", "content": "hi"}]
    assert tracker.observe_request(model="gpt-4o-mini", tools=None, messages=m3) == "system"
    assert tracker.divergence_count == 1

    p1 = request_pieces(model="m", tools=[{"a": 1, "b": 2}], messages=m1)
    p2 = request_pieces(model="m", tools=[{"b": 2, "a": 1}], messages=m1)
    assert diverged_at(p1, p2) == "none"


def test_context_repair_pruning_and_compression(tmp_path: Path) -> None:
    broken = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "orphan", "content": "drop me"},
        {"role": "user", "content": "u1"},
        {"role": "user", "content": "u2"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a"}}}],
        },
        {"role": "user", "content": "next turn"},
    ]
    repaired = repair_transcript(broken)
    roles = [m["role"] for m in repaired]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert "u1" in repaired[1]["content"] and "u2" in repaired[1]["content"]

    big_payload = "X" * 1200
    long_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "tool", "tool_call_id": "t1", "name": "read_file", "content": big_payload},
        {"role": "tool", "tool_call_id": "t2", "name": "read_file", "content": big_payload, "_pinned": True},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
    pruned, saved = prune_old_tool_results(long_msgs, keep_recent_messages=2, max_result_chars=200)
    assert saved > 500
    assert len(pruned[2]["content"]) < 300
    assert pruned[3]["content"] == big_payload  # _pinned protected

    with scoped_home(tmp_path / "comp_home"):
        compressor = ContextCompressor(keep_recent_messages=2, archive_dir=tmp_path / "archives")
        many = [{"role": "system", "content": "sys"}]
        for i in range(8):
            many.append({"role": "user", "content": f"user message {i}"})
            many.append({"role": "assistant", "content": f"assistant message {i}"})
        compacted, did = compressor.compress(many, session_id="s1")
        assert did is True
        assert compressor.compaction_count == 1
        assert any(m.get("_compressed_summary") for m in compacted)
        assert list((tmp_path / "archives").glob("compact_*.json"))


def test_guardrails_cycle_stubbing_and_caps() -> None:
    guard = ToolLoopGuardrail(
        loop_caps=LoopCapConfig(max_web_searches=1, max_subagents=2),
        exact_failure_warn_after=1,
        exact_failure_block_after=2,
        no_progress_warn_after=2,
        no_progress_block_after=3,
    )

    assert guard.before_call("web_search", {"query": "a"}).action == "allow"
    assert guard.before_call("web_search", {"query": "b"}).action == "halt"

    # Alternating A, B, A, B cycle detection + large result stubbing
    large = "R" * 600
    d1 = guard.record_outcome("read_file", {"path": "a"}, large)
    d2 = guard.record_outcome("search_files", {"pattern": "x"}, "hit")
    assert d1.action == "allow" and d2.action == "allow"

    d3 = guard.record_outcome("read_file", {"path": "a"}, large)
    assert d3.stub_result is not None
    assert json.loads(d3.stub_result)["deduplicated_stub"] is True

    d4 = guard.record_outcome("search_files", {"pattern": "x"}, "hit")
    assert d4.action == "steer"

    guard.record_outcome("read_file", {"path": "a"}, large)
    d6 = guard.record_outcome("search_files", {"pattern": "x"}, "hit")
    assert d6.action == "halt"

    # Exact failure & progress reset
    g2 = ToolLoopGuardrail(exact_failure_warn_after=1, exact_failure_block_after=2)
    g2.record_outcome("read_file", {"path": "missing"}, '{"success": false}', is_error=True)
    assert g2.before_call("read_file", {"path": "missing"}).action == "warn"
    g2.record_outcome("write_file", {"path": "ok"}, '{"success": true}', is_error=False)
    assert g2.before_call("read_file", {"path": "missing"}).action == "allow"

    rep = RepetitionGuard(ngram_words=4, max_repeats=3)
    assert rep.is_repetitive("alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta") is True


def test_redaction_file_safety_checkpoints_and_verify(tmp_path: Path) -> None:
    raw = "key=sk-abcdefghijklmnop12345 db=postgres://admin:s3cr3t@db.local:5432/app phone=13812345678"
    scrubbed = redact_text(raw, redact_phi=True)
    assert "sk-abcdefghijklmnop12345" not in scrubbed
    assert "s3cr3t" not in scrubbed
    assert "13812345678" not in scrubbed
    traj = redact_trajectory_messages([{"role": "user", "content": raw}], redact_phi=True)
    assert "[REDACTED_API_KEY]" in traj[0]["content"]

    ws = tmp_path / "safe_ws"
    ws.mkdir()
    fs = FileSafetyGuard(ws)
    assert fs.check_write_path(ws / "ok.txt")[0] is True
    assert fs.check_write_path(tmp_path / "escape.txt")[0] is False
    assert fs.check_shell_command("rm -rf /")[0] is False
    assert fs.check_shell_command("pytest -q")[0] is True

    cp_mgr = CheckpointManager(tmp_path / "cps")
    existing = ws / "data.txt"
    existing.write_text("v1", encoding="utf-8")
    created = ws / "new.txt"
    rec = cp_mgr.create([existing, created], label="before_edit")
    existing.write_text("v2", encoding="utf-8")
    created.write_text("temp", encoding="utf-8")
    cp_mgr.rollback(rec.checkpoint_id)
    assert existing.read_text(encoding="utf-8") == "v1"
    assert not created.exists()

    flag = {"ok": False}
    runner = VerificationRunner([VerificationCheck("tests_pass", lambda: (flag["ok"], "check flag"))])
    gate = VerificationStopGate(runner, max_retries=2)
    allowed, feedback, _ = gate.evaluate()
    assert allowed is False and "tests_pass" in feedback
    flag["ok"] = True
    allowed2, _, _ = gate.evaluate()
    assert allowed2 is True
