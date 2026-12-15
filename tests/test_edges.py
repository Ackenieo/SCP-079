"""Tests for IM gateway, CDP browser, speech TTS/STT, and cron scheduler."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from son.agent import AgentCore
from son.browser import BrowserSessionManager
from son.config import BrowserConfig, load_config
from son.cron import CronJobStore, CronScheduler, matches_cron
from son.gateway import (
    DiscordAdapter,
    FeishuAdapter,
    GatewayAdapter,
    GatewayRouter,
    InboundMessage,
    OutboundMessage,
    SessionTurnGuard,
    SlackAdapter,
    TelegramAdapter,
    WeChatAdapter,
)
from son.llm import LLMConfig, OpenAICompatClient
from son.paths import scoped_home
from son.speech import OpenAICompatSTT, OpenAICompatTTS
from son.tools import ToolRegistry, register_builtin_tools


class _RecordingAdapter(GatewayAdapter):
    platform = "telegram"

    def __init__(self) -> None:
        self.sent: list[OutboundMessage] = []

    def parse_webhook(self, payload: dict[str, Any]) -> InboundMessage | None:
        del payload
        return None

    def send(self, message: OutboundMessage) -> dict[str, Any]:
        self.sent.append(message)
        return {"ok": True}


def test_gateway_guard_inline_bypass_and_adapters(tmp_path: Path) -> None:
    guard = SessionTurnGuard()
    m1 = InboundMessage(platform="telegram", chat_id="c1", user_id="u1", text="hello")
    m2 = InboundMessage(platform="telegram", chat_id="c1", user_id="u1", text="second")
    ctrl = InboundMessage(platform="telegram", chat_id="c1", user_id="u1", text="/approve abc123")

    assert guard.admit(m1) == "run_now"
    assert guard.admit(m2) == "queued"
    assert guard.admit(ctrl) == "inline_control"
    assert guard.finish("telegram:c1") == [m2]

    # Webhook parsing across all 5 adapters
    assert TelegramAdapter().parse_webhook({"message": {"chat": {"id": 1}, "from": {"id": 2}, "text": "hi"}}).text == "hi"
    assert DiscordAdapter().parse_webhook({"channel_id": "1", "author": {"id": "2"}, "content": "hi"}).text == "hi"
    assert SlackAdapter().parse_webhook({"event": {"channel": "C1", "user": "U1", "text": "hi"}}).text == "hi"
    assert WeChatAdapter().parse_webhook({"FromUserName": "wx1", "Content": "hi"}).text == "hi"
    assert FeishuAdapter().parse_webhook({"event": {"message": {"chat_id": "oc1", "content": "hi"}, "sender": {"sender_id": {"open_id": "ou1"}}}}).text == "hi"

    # GatewayRouter refuses data_synth mode
    with pytest.raises(RuntimeError):
        GatewayRouter(lambda _: None, mode="data_synth")  # type: ignore[arg-type]

    # End-to-end /approve bypasses active turn inside GatewayRouter
    with scoped_home(tmp_path / "gw_home"):
        cfg = load_config().with_mode("companion")
        llm = OpenAICompatClient(
            LLMConfig(max_retries=0),
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
            ),
        )
        adapter = _RecordingAdapter()
        router = GatewayRouter(
            lambda key: AgentCore(cfg, llm_client=llm, session_id=key.replace(":", "_")),
            adapters={"telegram": adapter},
            mode="companion",
        )
        try:
            agent = router._get_agent("telegram:c1")
            staged = agent.memory.propose_clinical("allergies", "Sulfa rash", tainted=False)
            router.guard.active_sessions.add("telegram:c1")
            res = router.handle_message(
                InboundMessage(
                    platform="telegram",
                    chat_id="c1",
                    user_id="owner1",
                    text=f"/approve {staged['item_id']}",
                )
            )
            assert res["status"] == "inline_control"
            assert "Approved" in res["reply"]
            assert agent.memory.clinical.get_facts()["allergies"][0]["value"] == "Sulfa rash"
        finally:
            router.close()


def test_browser_and_speech_mocked_transports(tmp_path: Path) -> None:
    cdp_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json=[{"id": "t1", "title": "Guideline", "url": "https://example.org", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/t1"}],
        )
    )
    mgr = BrowserSessionManager(BrowserConfig(engine="camofox"), transport=cdp_transport)
    out = mgr.execute_action("navigate", url="https://example.org/clinical")
    assert out["success"] is True and out["active_targets"] == 1

    tts_transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b"FAKE_MP3_BYTES"))
    tts = OpenAICompatTTS(api_key="k", transport=tts_transport)
    audio_file = tmp_path / "out.mp3"
    tts_res = tts.synthesize("Take medication after meal.", audio_file)
    assert tts_res.bytes_written == len(b"FAKE_MP3_BYTES")

    stt_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"text": "I have a mild headache"}))
    stt = OpenAICompatSTT(api_key="k", transport=stt_transport)
    stt_res = stt.transcribe(audio_file)
    assert stt_res.text == "I have a mild headache"


def test_cron_schedule_and_mode_gating(tmp_path: Path) -> None:
    dt = datetime(2026, 12, 15, 8, 30, tzinfo=timezone.utc)  # Tuesday (cron dow=2)
    assert matches_cron("30 8 * * 2", dt) is True
    assert matches_cron("*/15 8 * * 1-5", dt) is True
    assert matches_cron("0 9 * * *", dt) is False

    with scoped_home(tmp_path / "cron_home"):
        store = CronJobStore()
        job = store.add_job(name="Morning BP", schedule="30 8 * * *", prompt="Time to take blood pressure")
        scheduler = CronScheduler(store)
        fired: list[str] = []
        ids = scheduler.run_due(dt, lambda j: fired.append(j.name))
        assert ids == [job.job_id]
        assert fired == ["Morning BP"]
        # Same minute slot will not double-fire
        assert scheduler.due_jobs(dt) == []

        reg = ToolRegistry()
        register_builtin_tools(reg)
        blocked = reg.dispatch("cron_manage", {"action": "list"}, context={"mode": "data_synth"})
        assert blocked.blocked is True
