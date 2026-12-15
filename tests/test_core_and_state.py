"""Tests for config, scoped homes, StateStore+FTS5, HookBus, and AgentCore."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from son.agent import AgentCore
from son.config import load_config
from son.hooks import HookBus, HookDecision
from son.llm import LLMConfig, OpenAICompatClient
from son.paths import get_son_home, scoped_home, state_db_path
from son.state import StateStore


def _openai_json(content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_config_and_scoped_home(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text("runtime:\n  mode: data_synth\nllm:\n  model: qwen-max\n", encoding="utf-8")

    cfg = load_config(cfg_file)
    assert cfg.runtime.mode == "data_synth"
    assert cfg.llm.model == "qwen-max"
    assert cfg.with_mode("companion").runtime.mode == "companion"

    before = get_son_home()
    custom = tmp_path / "profile_a"
    with scoped_home(custom) as active:
        assert active == custom.resolve()
        assert state_db_path() == custom.resolve() / "state.db"
    assert get_son_home() == before


def test_state_store_fts5_and_audit_chain(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    with StateStore(db) as store:
        sid = store.create_session(mode="companion", model="gpt-4o-mini")
        store.append_message(sid, role="user", content="Patient reports severe chest pain radiating to jaw.")
        store.append_message(sid, role="assistant", content="Evaluating acute coronary syndrome red flags.")
        hits = store.search_messages("chest pain")
        assert len(hits) == 1
        assert hits[0]["session_id"] == sid

        h1 = store.append_audit(sid, "pre_tool", {"tool": "read_file"})
        h2 = store.append_audit(sid, "post_tool", {"tool": "read_file", "ok": True})
        assert h1 != h2
        assert store.verify_audit_chain() is True


def test_hook_bus_pass_block_and_transform() -> None:
    bus = HookBus()
    assert bus.run_pre_tool_call("read_file", {"path": "a.txt"}, {}).action == "allow"

    class GuardMiddleware:
        def pre_tool_call(self, tool_name: str, args: dict[str, Any], context: dict[str, Any]) -> HookDecision | None:
            del args, context
            if tool_name == "shell_exec":
                return HookDecision(action="block", message="Blocked by security guardrail")
            return None

        def transform_tool_result(self, tool_name: str, args: dict[str, Any], result: str, context: dict[str, Any]) -> str:
            del tool_name, args, context
            return result + " [AUDITED]"

    bus.register_tool_middleware(GuardMiddleware())
    assert bus.run_pre_tool_call("shell_exec", {}, {}).action == "block"
    assert bus.run_transform_tool_result("read_file", {}, "ok", {}) == "ok [AUDITED]"


def test_agent_prompt_cache_invariant_and_tool_loop(tmp_path: Path) -> None:
    turn_idx = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            payload = _openai_json(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "memory_manage",
                            "arguments": json.dumps(
                                {"action": "add", "target": "user", "content": "Prefer concise bullet replies"}
                            ),
                        },
                    }
                ],
            )
        else:
            payload = _openai_json(content="Noted your concise preference.")
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(_handler)
    cfg = load_config().with_mode("companion")
    client = OpenAICompatClient(LLMConfig(max_retries=0), transport=transport)

    with scoped_home(tmp_path / "home"):
        with AgentCore(cfg, llm_client=client) as agent:
            initial_prefix = agent.frozen_system_prompt
            res = agent.run_turn("Please always keep answers concise.")
            assert res.tool_calls_count == 1
            assert res.final_response == "Noted your concise preference."
            # Prompt-caching invariant: system prompt never mutates mid-conversation
            assert agent.frozen_system_prompt == initial_prefix
            assert agent.messages[0]["content"] == initial_prefix
            assert "Prefer concise bullet replies" in agent.memory.soft.snapshot()
