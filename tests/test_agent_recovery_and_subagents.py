"""Tests for error classification, live AgentCore recovery, SSE streaming, auxiliary, subagents, voice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from son.agent import (
    AgentCore,
    AuxiliaryClient,
    CredentialEntry,
    CredentialPool,
    FailoverReason,
    FallbackRoute,
    FallbackRouter,
    StreamCallbacks,
    SubagentManager,
    SubagentSpec,
    TelemetryEmitter,
    UsageAccounting,
    VoiceTurnRouter,
    classify_error,
    generate_session_title,
)
from son.config import LLMConfig, load_config
from son.llm import OpenAICompatClient
from son.paths import scoped_home
from son.speech import OpenAICompatSTT, OpenAICompatTTS


def _ok_payload(content: str, *, finish_reason: str = "stop", tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {
        "id": "cmpl-rec",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
    }


def test_error_classification_matrix() -> None:
    e429 = classify_error(429, "Too many requests", headers={"Retry-After": "3"})
    assert e429.reason == FailoverReason.rate_limit
    assert e429.should_rotate_credential is True
    assert e429.retry_after_seconds == 3.0

    e_ctx = classify_error(400, "maximum context length exceeded")
    assert e_ctx.reason == FailoverReason.context_overflow
    assert e_ctx.should_compress is True

    e_role = classify_error(400, "Conversation roles must alternate")
    assert e_role.reason == FailoverReason.role_alternation
    assert e_role.should_merge_roles is True

    e_stream = classify_error(RuntimeError("stream_empty_frame: no payload"))
    assert e_stream.reason == FailoverReason.stream_empty_frame
    assert e_stream.should_disable_streaming is True


def test_agent_live_failover_overflow_and_credential_rotation(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        auth = req.headers.get("Authorization", "")
        calls.append({"auth": auth, "body": json.loads(req.content)})
        n = len(calls)
        if n == 1:
            return httpx.Response(429, json={"error": {"message": "Rate limit hit"}})
        if n == 2:
            return httpx.Response(400, json={"error": {"message": "maximum context length exceeded"}})
        return httpx.Response(200, json=_ok_payload("<think>internal check</think>Recovered cleanly."))

    pool = CredentialPool([CredentialEntry("k1", "key_one"), CredentialEntry("k2", "key_two")])
    llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(_handler))
    cfg = load_config().with_mode("companion")

    with scoped_home(tmp_path / "rec_home"):
        with AgentCore(
            cfg,
            llm_client=llm,
            credential_pool=pool,
            auxiliary_client=AuxiliaryClient(None),
        ) as agent:
            # Seed enough history so ContextCompressor can compact on 400 overflow
            for i in range(6):
                agent.messages.append({"role": "user", "content": f"old q {i}"})
                agent.messages.append({"role": "assistant", "content": f"old a {i}"})

            res = agent.run_turn("Current symptom question")
            assert res.final_response == "Recovered cleanly."
            assert "internal check" in res.reasoning
            assert res.compacted is True
            assert len(calls) == 3
            assert calls[0]["auth"] == "Bearer key_one"
            assert calls[1]["auth"] == "Bearer key_two"
            assert calls[2]["auth"] == "Bearer key_two"
            assert len(calls[2]["body"]["messages"]) < len(calls[1]["body"]["messages"])


def test_agent_sse_streaming_and_empty_nudge(tmp_path: Path) -> None:
    attempt = {"n": 0}
    deltas: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        del req
        attempt["n"] += 1
        if attempt["n"] == 1:
            # Stream empty content first -> triggers EmptyResponseGuard nudge
            sse = (
                'data: {"choices":[{"delta":{"content":""},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        sse = (
            'data: {"choices":[{"delta":{"reasoning_content":"step1 "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})

    llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(_handler))
    cfg = load_config().with_mode("companion")
    cb = StreamCallbacks(on_text_delta=lambda d: deltas.append(d))

    with scoped_home(tmp_path / "sse_home"):
        with AgentCore(cfg, llm_client=llm, stream=True, stream_callbacks=cb) as agent:
            res = agent.run_turn("Say hi")
            assert res.final_response == "Hello world"
            assert "step1" in res.reasoning
            assert deltas == ["Hello ", "world"]


def test_auxiliary_subagents_telemetry_and_voice_route(tmp_path: Path) -> None:
    aux_calls = {"n": 0}

    def _aux_handler(req: httpx.Request) -> httpx.Response:
        del req
        aux_calls["n"] += 1
        if aux_calls["n"] == 1:
            return httpx.Response(200, json=_ok_payload("not valid json"))
        return httpx.Response(200, json=_ok_payload('```json\n{"ok": true, "score": 9}\n```'))

    aux_llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(_aux_handler))
    aux = AuxiliaryClient(aux_llm)
    parsed = aux.complete_json("judge", [{"role": "user", "content": "score this"}])
    assert parsed == {"ok": True, "score": 9}
    assert generate_session_title("Chest pain evaluation for 58yo male") == "Chest pain evaluation for 58yo male"

    # Parallel subagents with secret redaction and depth limit
    sub_llm = OpenAICompatClient(
        LLMConfig(max_retries=0),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=_ok_payload('{"summary": "done sk-secretkey1234567890"}'))
        ),
    )
    cfg = load_config().with_mode("data_synth")
    mgr = SubagentManager(parent_config=cfg, agent_factory=AgentCore, llm_client=sub_llm, depth=0, max_depth=1)
    batch = mgr.run_batch(
        [
            SubagentSpec(role="reviewer-1", prompt="Check guideline A"),
            SubagentSpec(role="reviewer-2", prompt="Check guideline B"),
        ]
    )
    assert len(batch) == 2
    assert all(r.status == "completed" for r in batch)
    assert all("[REDACTED_API_KEY]" in r.output for r in batch)

    deep_mgr = SubagentManager(parent_config=cfg, agent_factory=AgentCore, llm_client=sub_llm, depth=1, max_depth=1)
    blocked = deep_mgr.spawn(SubagentSpec(role="too-deep", prompt="noop"))
    assert blocked.status == "blocked"

    # Telemetry & usage accounting
    usage = UsageAccounting()
    cost = usage.record(model="gpt-4o-mini", prompt_tokens=1000, completion_tokens=500, cached_tokens=400)
    assert cost > 0
    emitter = TelemetryEmitter(tmp_path / "telemetry.jsonl")
    emitter.emit("turn_summary", iterations=1, cost_usd=cost)
    assert (tmp_path / "telemetry.jsonl").exists()

    # VoiceTurnRouter end-to-end in companion mode, refused in data_synth
    with scoped_home(tmp_path / "voice_home"):
        comp_cfg = load_config().with_mode("companion")
        voice_llm = OpenAICompatClient(
            LLMConfig(max_retries=0),
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_ok_payload("Please take your medicine."))),
        )
        stt = OpenAICompatSTT(api_key="k", transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"text": "Medicine reminder?"})))
        tts = OpenAICompatTTS(api_key="k", transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"MP3DATA")))
        in_audio = tmp_path / "in.wav"
        in_audio.write_bytes(b"RIFF")
        out_audio = tmp_path / "out.mp3"

        with AgentCore(comp_cfg, llm_client=voice_llm) as comp_agent:
            vrouter = VoiceTurnRouter(comp_agent, stt, tts)
            vres = vrouter.handle_audio_turn(in_audio, out_audio)
            assert vres.transcript == "Medicine reminder?"
            assert vres.response_text == "Please take your medicine."
            assert out_audio.read_bytes() == b"MP3DATA"

        with AgentCore(cfg, llm_client=voice_llm) as synth_agent:
            with pytest.raises(RuntimeError):
                VoiceTurnRouter(synth_agent, stt, tts)
