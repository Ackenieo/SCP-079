"""Regression checks for the concurrency / isolation / dead-path review fixes."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import httpx

from son.agent import AgentCore
from son.agent.core import _UNBACKED_MEMORY_CLAIM_RE
from son.agent.prompt_builder import PromptAssembler
from son.agent.redaction import FileSafetyGuard
from son.agent.transport import ChatCompletionsTransport
from son.approval import WriteApprovalQueue
from son.cli import _CLITraceHook, _render_banner
from son.config import LLMConfig, MemoryConfig, load_config
from son.hooks import HookBus
from son.llm import OpenAICompatClient
from son.memory import ClinicalFactsStore, DualZoneMemory, MemoryManager
from son.paths import scoped_home
from son.state import StateStore
from son.tools import ToolRegistry, ToolSpec, register_builtin_tools, resolve_toolsets


def test_state_store_is_safe_across_threads(tmp_path):
    with StateStore(tmp_path / "s.db") as st:
        sid = st.create_session(session_id="s1")

        def work(i: int) -> None:
            st.append_message(sid, role="user", content=f"chest pain {i}")
            st.append_audit(sid, "tool_call", {"i": i})
            st.search_messages("chest", session_id=sid)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(work, range(40)))

        seqs = [m["seq"] for m in st.get_messages(sid)]
        assert seqs == list(range(1, 41))
        assert st.verify_audit_chain() is True


def test_include_cannot_widen_toolsets():
    reg = ToolRegistry()
    register_builtin_tools(reg)
    names = {
        s["function"]["name"]
        for s in reg.get_schemas(
            toolsets=resolve_toolsets(("medical_loop",)),
            include=("read_file", "memory_manage", "clinical_facts_propose"),
        )
    }
    assert names == {"read_file"}


def test_clinical_auto_commit_when_approval_disabled(tmp_path):
    store = ClinicalFactsStore(tmp_path, require_approval=False)
    res = store.propose_update(
        category="allergies",
        value="Penicillin",
        approval_queue=WriteApprovalQueue(tmp_path / "q.json"),
    )
    assert res["committed"] is True
    assert store.get_facts()["allergies"][0]["value"] == "Penicillin"


def test_crashing_hook_is_isolated():
    class Boom:
        def pre_tool_call(self, *a):
            raise RuntimeError("boom")

    bus = HookBus()
    bus.register_tool_middleware(Boom())
    assert bus.run_pre_tool_call("read_file", {}, {}).action == "allow"


def test_stream_requests_usage_and_errors_carry_status():
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(429, text="slow down")

    tr = ChatCompletionsTransport(LLMConfig(max_retries=0), transport=httpx.MockTransport(handler))
    for stream in (True, False):
        try:
            tr.send([{"role": "user", "content": "hi"}], stream=stream)
        except Exception as exc:  # noqa: BLE001
            assert getattr(exc, "status_code", None) == 429
        else:
            raise AssertionError("expected LLMError")
        if stream:
            assert seen["stream_options"] == {"include_usage": True}


def _msg_resp(content: str, *, tool_calls: list[dict] | None = None) -> httpx.Response:
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}]})


def test_context_tainted_resets_per_turn(tmp_path):
    n = {"i": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        del req
        n["i"] += 1
        if n["i"] == 1:
            return _msg_resp("", tool_calls=[{"id": "t1", "type": "function", "function": {"name": "ext_search", "arguments": "{}"}}])
        return _msg_resp("Done.")

    reg = ToolRegistry()
    register_builtin_tools(reg)
    reg.register(
        ToolSpec(
            name="ext_search",
            toolset="mcp",
            description="Untrusted external lookup",
            parameters={"type": "object", "properties": {}},
            handler=lambda a, c: {"ok": True},
            untrusted_output=True,
        )
    )
    with scoped_home(tmp_path / "taint_home"):
        llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(handler))
        with AgentCore(load_config(), llm_client=llm, registry=reg) as agent:
            assert agent.run_turn("Search online").tainted is True
            assert agent.run_turn("My allergy is sulfa").tainted is False


def test_repetition_guard_retries_once(tmp_path):
    n = {"i": 0}
    repeated = "\n".join(["This exact clinical sentence keeps repeating over and over."] * 4)

    def handler(req: httpx.Request) -> httpx.Response:
        del req
        n["i"] += 1
        return _msg_resp(repeated if n["i"] == 1 else "Concise final guidance.")

    with scoped_home(tmp_path / "rep_home"):
        llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(handler))
        with AgentCore(load_config(), llm_client=llm) as agent:
            res = agent.run_turn("Help")
            assert res.final_response == "Concise final guidance."
            assert n["i"] == 2


def test_delegate_task_exposed_by_default(tmp_path):
    with scoped_home(tmp_path / "del_home"):
        llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(lambda r: _msg_resp("ok")))
        with AgentCore(load_config(), llm_client=llm) as agent:
            names = {s["function"]["name"] for s in agent._active_schemas()}
            assert "delegate_task" in names


def test_outside_workspace_write_requires_consent(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    denied = FileSafetyGuard(ws, confirm_outside_write=lambda p: False)
    ok, err = denied.check_write_path(outside)
    assert ok is False and "outside workspace" in err

    allowed = FileSafetyGuard(ws, confirm_outside_write=lambda p: p == outside.resolve())
    assert allowed.check_write_path(outside) == (True, "")


def test_soft_clinical_redirect_auto_commits_when_approval_disabled(tmp_path):
    with scoped_home(tmp_path / "auto_mem"):
        mem = DualZoneMemory(config=MemoryConfig(require_clinical_approval=False))
        res = mem.write_soft("add", "memory", "Patient has severe penicillin allergy")
        assert res["committed"] is True
        assert res["auto_routed_to"] == "clinical_facts"
        assert "penicillin allergy" in mem.clinical.get_facts()["history"][0]["value"]


def test_cli_trace_hook_emits_tool_events():
    import io

    buf = io.StringIO()
    hook = _CLITraceHook(enabled=True, stream=buf)
    hook.pre_llm_call([], {"iteration": 1})
    hook.pre_tool_call("memory_manage", {"action": "add"}, {})
    hook.post_tool_call("memory_manage", {"action": "add"}, '{"success": true}', {})
    out = buf.getvalue()
    assert "⋯ iter 1 · thinking..." in out
    assert "⚙ memory_manage(" in out
    assert "✓ memory_manage · ok:" in out


def test_cli_doctor_banner_renders(tmp_path):
    with scoped_home(tmp_path / "banner_home"):
        llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(lambda r: _msg_resp("ok")))
        with AgentCore(load_config(), llm_client=llm, workspace_dir=tmp_path) as agent:
            banner = _render_banner(agent, tmp_path, True)
            assert "██████╗" in banner
            assert "Doctor Agent" in banner
            assert "Memory" in banner


def test_state_store_search_chinese_and_mixed_text(tmp_path):
    from son.state import StateStore

    with StateStore(tmp_path / "cjk.db") as st:
        s1 = st.create_session(session_id="s1")
        s2 = st.create_session(session_id="s2")
        st.append_message(s1, role="user", content="我叫richard，有高血压病史，对青霉素过敏，吃氨氯地平。")
        st.append_message(s2, role="user", content="今天天气不错")

        assert len(st.search_messages("过敏")) == 1
        assert len(st.search_messages("richard")) == 1
        hits = st.search_messages("我有什么病和过敏史？", exclude_session_id=s2, role="user")
        assert len(hits) == 1 and hits[0]["session_id"] == "s1"


def test_agent_recalls_past_session_user_messages(tmp_path):
    seen_msgs: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_msgs.append(str(body["messages"][-1]["content"]))
        return _msg_resp("OK")

    with scoped_home(tmp_path / "cross_mem"):
        cfg = load_config()
        with AgentCore(cfg, llm_client=OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(handler))) as a1:
            a1.run_turn("我叫richard，对青霉素过敏，有高血压病史。")
        with AgentCore(cfg, llm_client=OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(handler))) as a2:
            frozen_before = a2.frozen_system_prompt
            res = a2.run_turn("另外我有什么病和过敏史？")
            assert res.tainted is False
            assert a2.frozen_system_prompt == frozen_before
            assert "青霉素过敏" in seen_msgs[-1]


def test_prompt_assembler_includes_memory_manager_snapshot(tmp_path):
    with scoped_home(tmp_path / "snap_home") as home:
        mem = DualZoneMemory(config=MemoryConfig(require_clinical_approval=False))
        res = mem.propose_clinical("chronic_conditions", "甲状腺功能亢进症（甲亢）")
        assert res["committed"] is True
        mm = MemoryManager(dual_zone=mem, son_home=home)
        assembled = PromptAssembler().assemble("Base", memory_manager=mm)
        assert "[Verified Clinical Facts (Read-Only)]" in assembled
        assert "甲亢" in assembled


def test_unbacked_memory_claim_triggers_tool_nudge(tmp_path):
    assert _UNBACKED_MEMORY_CLAIM_RE.search("请问您是想查询已记录在案的既往病史") is None
    assert (
        _UNBACKED_MEMORY_CLAIM_RE.search(
            "已为您记录并核实您的既往病史：甲亢。该信息已在 [Verified Clinical Facts] 中同步。"
        )
        is not None
    )

    calls = {"i": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        del req
        calls["i"] += 1
        if calls["i"] == 1:
            return _msg_resp("已为您记录并核实您的既往病史：甲亢。该信息已在 [Verified Clinical Facts] 中同步。")
        if calls["i"] == 2:
            return _msg_resp(
                "",
                tool_calls=[
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {
                            "name": "clinical_facts_propose",
                            "arguments": json.dumps({"category": "chronic_conditions", "value": "甲亢"}),
                        },
                    }
                ],
            )
        return _msg_resp("已为您保存既往病史：甲亢。")

    with scoped_home(tmp_path / "claim_home"):
        cfg = load_config()
        cfg = cfg.model_copy(
            update={"memory": cfg.memory.model_copy(update={"require_clinical_approval": False})}
        )
        llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(handler))
        with AgentCore(cfg, llm_client=llm) as agent:
            res = agent.run_turn("我有甲亢")
            assert res.tool_calls_count == 1
            assert calls["i"] == 3
            facts = agent.memory.clinical.get_facts()["chronic_conditions"]
            assert any(item["value"] == "甲亢" for item in facts)
            assert agent.state.search_messages("0 tool calls") == []
