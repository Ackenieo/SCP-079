"""Regression checks for the concurrency / isolation / dead-path review fixes."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import httpx

from son.agent import AgentCore
from son.agent.transport import ChatCompletionsTransport
from son.approval import WriteApprovalQueue
from son.config import LLMConfig, load_config
from son.hooks import HookBus
from son.llm import OpenAICompatClient
from son.memory import ClinicalFactsStore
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
