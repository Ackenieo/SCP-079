"""Comprehensive behavioral & contract tests for the refactored ``son.speech`` subsystem."""

from __future__ import annotations

import contextvars
import json
import math
import struct
import sys
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from son.agent.core import AgentCore
from son.config import LLMConfig, STTConfig, TTSConfig, load_config
from son.llm import OpenAICompatClient
from son.paths import scoped_home
from son.speech import (
    CommandProviderError,
    CommandSTTProvider,
    CommandTTSProvider,
    LocalPiperTTS,
    LocalWhisperSTT,
    OpenAIRealtimeSTTSession,
    OpenAICompatSTT,
    OpenAICompatStreamingTTS,
    OpenAICompatTTS,
    PCMResampler,
    SPEECH_INTERRUPTED_NOTE,
    SentenceChunker,
    SpeakerPlaybackPipeline,
    SpeechTranscriber,
    SyncToStreamAdapter,
    TTSLeaseManager,
    VoiceActivityDetector,
    VoiceChatSession,
    align_int16_chunks,
    get_delivery_profile,
    is_tts_echo,
    is_voice_stop_phrase,
    is_whisper_hallucination,
    mark_speech_interrupted,
    normalize_local_whisper_model,
    normalize_stt_language,
    plan_cut_points,
    prepare_spoken_text,
    quote_placeholder_value,
    register_speech_tools,
    render_command_template,
    repair_audio_extension,
    run_command_provider,
    sniff_audio_ext,
    sniff_container,
    split_text_for_tts,
    take_speech_interrupted,
    transcribe_oversized,
    upload_limit,
    voice_stop_hint,
    wrap_pcm_as_wav,
)
from son.speech.base import STTResult
from son.speech.command_runner import filter_command_env
from son.tools.registry import ToolRegistry


def _ok_llm_payload(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-speech",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


def _pcm_tone(samples: int, amplitude: int = 2000) -> bytes:
    frames = [
        int(amplitude * math.sin(2.0 * math.pi * 440.0 * idx / 16000.0))
        for idx in range(samples)
    ]
    return struct.pack(f"<{samples}h", *frames)


def _pcm_silence(samples: int) -> bytes:
    return b"\x00\x00" * samples


def test_container_sniff_and_repair(tmp_path: Path) -> None:
    assert sniff_container(b"OggS\x00\x02") == "ogg"
    assert sniff_container(b"fLaC\x00\x00") == "flac"
    assert sniff_container(b"ID3\x03\x00") == "mp3"
    assert sniff_container(b"caff\x00\x01") == "caf"
    assert sniff_container(b"RIFF\x00\x00\x00\x00WAVEfmt ") == "wav"
    assert sniff_container(b"RIFF\x00\x00\x00\x00WEBP") is None
    assert sniff_container(b"\x00\x00\x00\x18ftypM4A ") == "m4a"
    assert sniff_container(b"\x00\x00\x00\x18ftypisom") == "mp4"
    assert sniff_container(b"\x1a\x45\xdf\xa3webm") == "webm"
    # ADTS AAC (layer bits == 00 -> 0xF1) vs MP3 frame sync (0xFB)
    assert sniff_container(b"\xff\xf1\x50\x80") == "aac"
    assert sniff_container(b"\xff\xfb\x90\x00") == "mp3"
    assert sniff_audio_ext(b"\x00\x00\x00\x18ftypisom") == ".m4a"

    wrong = tmp_path / "voice.ogg"
    wrong.write_bytes(b"ID3\x03\x00FAKE_MP3")
    repaired = repair_audio_extension(wrong)
    assert repaired.suffix == ".mp3"
    assert repaired.exists() and not wrong.exists()


def test_command_runner_quoting_env_and_timeout(tmp_path: Path) -> None:
    assert quote_placeholder_value("it's ok", "'", os_name="posix") == r"it'\''s ok"
    with pytest.raises(CommandProviderError):
        quote_placeholder_value("hello & calc", None, os_name="nt")

    rendered = render_command_template(
        "tool --flag {{raw}} \\{lit} --in {input_path}",
        {"input_path": "a b.wav"},
        os_name="posix",
    )
    assert rendered == "tool --flag {raw} {lit} --in 'a b.wav'"

    env = filter_command_env(extra_env={"CUSTOM_FLAG": "1"}, passthrough_keys=["NON_EXISTENT_X"])
    assert "OPENAI_API_KEY" not in env
    assert env["CUSTOM_FLAG"] == "1"

    py = sys.executable
    out_file = tmp_path / "cmd_out.wav"
    script = tmp_path / "synth_helper.py"
    script.write_text(
        "import pathlib, sys; pathlib.Path(sys.argv[2]).write_bytes(b'RIFF0000WAVE' + pathlib.Path(sys.argv[1]).read_bytes())",
        encoding="utf-8",
    )
    provider = CommandTTSProvider(f'"{py}" "{script}" {{input_path}} {{output_path}}')
    res = provider.synthesize("hello world", out_file)
    assert res.bytes_written > 12 and out_file.exists()

    stt_script = tmp_path / "stt_helper.py"
    stt_script.write_text(
        "import pathlib, sys; print('transcript:' + pathlib.Path(sys.argv[1]).name)",
        encoding="utf-8",
    )
    cmd_stt = CommandSTTProvider(f'"{py}" "{stt_script}" {{input_path}}')
    stt_out = cmd_stt.transcribe(out_file)
    assert "transcript:" in stt_out.text

    with pytest.raises(CommandProviderError):
        run_command_provider(f'"{py}" -c "import time; time.sleep(5)"', timeout=0.2)


def test_transcript_guards_and_text_normalization() -> None:
    assert is_whisper_hallucination("") is True
    assert is_whisper_hallucination("Thank you for watching.") is True
    assert is_whisper_hallucination("谢谢观看！") is True
    assert is_whisper_hallucination("患者持续胸痛2小时") is False

    assert is_voice_stop_phrase("Stop.") is True
    assert is_voice_stop_phrase("停止！") is True
    assert is_voice_stop_phrase("Stop taking aspirin without doctor approval") is False
    assert "Say " in voice_stop_hint(("stop",))

    spoken = "您的空腹血糖偏高，请继续保持低盐低脂饮食并按时复查。"
    assert is_tts_echo("请继续保持低盐低脂饮食并按时复查", spoken) is True
    assert is_tts_echo("停", spoken) is False  # short barge-in must not false-trigger

    md = (
        "### 检查建议\n"
        "- 体温 **36.5-39.2°C**，血压 `135/85 mmHg`，心率 88 bpm。\n"
        "详见 [指南](https://example.org/cap) 和 `chunk_id=STATPEARLS-ACS-001`。\n"
        "```python\nprint('secret_var')\n```\n"
        "血压占比提升 12%。"
    )
    norm = prepare_spoken_text(md)
    assert "###" not in norm and "```" not in norm and "https://" not in norm
    assert "STATPEARLS-ACS-001" not in norm
    assert "36.5 to 39.2 degrees Celsius" in norm
    assert "millimetres of mercury" in norm
    assert "beats per minute" in norm
    assert "12 percent" in norm


def test_delivery_chunking_streaming_and_leases(tmp_path: Path) -> None:
    chunks = split_text_for_tts("Sentence one is short. Sentence two is also short. " + ("word " * 20), max_chars=55)
    assert len(chunks) >= 3
    assert all(len(c) <= 55 for c in chunks)

    wav = wrap_pcm_as_wav(b"\x01\x02\x03\x04", sample_rate=16000)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert get_delivery_profile("telegram").codec == "libopus"

    chunker = SentenceChunker(min_len=8)
    assert chunker.feed("<think>internal ") == []
    assert chunker.feed("thought</think>First sentence complete. ") == ["First sentence complete."]
    assert chunker.feed("Tail") == []
    assert chunker.flush() == ["Tail"]

    # Interrupt latch
    mark_speech_interrupted(now=100.0)
    assert take_speech_interrupted(ttl_s=120.0, now=150.0) is True
    assert take_speech_interrupted(ttl_s=120.0, now=151.0) is False

    # Int16 alignment & mocked streaming TTS
    aligned = list(align_int16_chunks([b"\x01\x02\x03", b"\x04\x05\x06"]))
    assert aligned == [b"\x01\x02", b"\x03\x04\x05\x06"]

    stream_transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b"\x01\x02\x03\x04\x05\x06"))
    streamer = OpenAICompatStreamingTTS(
        TTSConfig(base_url="http://127.0.0.1:8080/v1"),
        api_key="k",
        transport=stream_transport,
    )
    played: list[bytes] = []
    pipe = SpeakerPlaybackPipeline(streamer, min_len=5, audio_sink=lambda b, sr: played.append(b))
    pipe.feed_delta("Hello patient. ")
    pipe.finish()
    assert b"".join(played) == b"\x01\x02\x03\x04\x05\x06"

    # Lease manager deterministic fake-timer test (multi-lease + cancel on reacquire + ctx isolation)
    scheduled: list[tuple[float, Any, bool]] = []

    class _FakeTimer:
        def __init__(self, delay: float, fn: Any) -> None:
            self.delay = delay
            self.fn = fn
            self.cancelled = False

        def start(self) -> None:
            scheduled.append((self.delay, self.fn, False))

        def cancel(self) -> None:
            self.cancelled = True

    ctx_tag: contextvars.ContextVar[str] = contextvars.ContextVar("ctx_tag", default="unset")
    events: list[str] = []
    mgr = TTSLeaseManager(default_keep_warm_seconds=10.0, timer_factory=_FakeTimer)

    tok = ctx_tag.set("profile-a")
    try:
        mgr.acquire("cli", owner_key="a", warm_fn=lambda: events.append(f"warm:{ctx_tag.get()}"), release_fn=lambda: events.append(f"rel:{ctx_tag.get()}"))
        mgr.acquire("voice", owner_key="a")
    finally:
        ctx_tag.reset(tok)

    assert events == ["warm:profile-a"]
    mgr.release("cli", owner_key="a")
    assert events == ["warm:profile-a"]  # still held by voice lease
    mgr.release("voice", owner_key="a")
    assert len(scheduled) == 1
    # Re-acquire before timer fires must supersede stale timer (preserving profile-a ctx)
    tok2 = ctx_tag.set("profile-a")
    try:
        mgr.acquire("cli", owner_key="a")
    finally:
        ctx_tag.reset(tok2)
    scheduled[0][1]()  # simulate stale timer callback
    assert events == ["warm:profile-a"]
    mgr.release("cli", owner_key="a", keep_warm_seconds=0.0)
    assert events == ["warm:profile-a", "rel:profile-a"]

    # Long text splitting via OpenAICompatTTS
    tts_calls: list[str] = []

    def _tts_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        tts_calls.append(body["input"])
        return httpx.Response(200, content=wrap_pcm_as_wav(b"\x01\x02" * 16, sample_rate=16000))

    long_tts = OpenAICompatTTS(
        TTSConfig(max_text_length=30, normalize_markdown=False),
        api_key="k",
        transport=httpx.MockTransport(_tts_handler),
    )
    out_wav = tmp_path / "combined.wav"
    res = long_tts.synthesize("First sentence is here. Second sentence follows here.", out_wav)
    assert res.chunks >= 2 and len(tts_calls) >= 2
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnframes() == 32

    # LocalPiperTTS python voice loader + warm/release + SyncToStreamAdapter
    class _FakePiperVoice:
        def synthesize(self, text: str, wf_obj: Any) -> None:
            wf_obj.setnchannels(1)
            wf_obj.setsampwidth(2)
            wf_obj.setframerate(16000)
            wf_obj.writeframes(b"\x01\x02" * 8)

    piper = LocalPiperTTS(voice_loader=lambda m: _FakePiperVoice())
    piper_out = tmp_path / "piper_py.wav"
    pres = piper.synthesize("hello piper", piper_out)
    assert pres.container == "wav" and pres.bytes_written > 44
    adapted = list(SyncToStreamAdapter(piper).stream("short sentence"))
    assert len(b"".join(adapted)) == 16
    piper.release()


def test_transcription_chunking_local_fallback_and_realtime(tmp_path: Path) -> None:
    assert upload_limit("openai_compat", "gpt-4o-mini-transcribe")[1] == 450.0
    cuts = plan_cut_points(1000.0, 400.0, [385.0, 770.0], max_lookback_s=60.0)
    assert cuts == [385.0, 770.0]

    big_file = tmp_path / "long_note.wav"
    big_file.write_bytes(wrap_pcm_as_wav(b"\x01\x02" * 1000))
    seg_results = iter(["Part one chest pain.", "Part two relief after rest."])
    oversized_res = transcribe_oversized(
        big_file,
        (500, 100.0),
        lambda p: STTResult(text=next(seg_results), provider="mock_stt"),
        ffmpeg_bin="",
        duration_probe=lambda p: 250.0,
        silence_finder=lambda p: [90.0, 185.0],
        segment_splitter=lambda src, cuts, dur, d: [src, src],
    )
    assert oversized_res.text == "Part one chest pain. Part two relief after rest."
    assert oversized_res.segments == ("Part one chest pain.", "Part two relief after rest.")

    assert normalize_stt_language("繁體中文") == "zh"
    assert normalize_stt_language("en_US") == "en"
    assert normalize_local_whisper_model("gpt-4o-mini-transcribe") == "base"
    assert normalize_local_whisper_model("large-v3") == "large-v3"

    # CUDA init error auto-fallback to CPU
    attempts: list[tuple[str, str]] = []

    class _FakeSeg:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeFWModel:
        def transcribe(self, path: str, **kwargs: Any):
            return [_FakeSeg("患者自诉发热")], type("Info", (), {"language": "zh"})()

    def _loader(model_name: str, *, device: str, compute_type: str):
        attempts.append((device, compute_type))
        if device != "cpu":
            raise RuntimeError("CUDA driver version is insufficient")
        return _FakeFWModel()

    audio_in = tmp_path / "sample.wav"
    audio_in.write_bytes(wrap_pcm_as_wav(b"\x01\x02" * 100))
    fw = LocalWhisperSTT(backend="faster_whisper", device="cuda", model_loader=_loader)
    fw_res = fw.transcribe(audio_in, language="简体中文")
    assert attempts == [("cuda", "default"), ("cpu", "int8")]
    assert fw.loaded_device == "cpu" and fw_res.text == "患者自诉发热"
    fw.release()

    # PCM Resampler & Realtime WS STT session
    up = PCMResampler(16000, 24000)
    resampled = up(_pcm_tone(160))
    assert len(resampled) > 320 and len(resampled) % 2 == 0

    down = PCMResampler(48000, 16000)
    downsampled = down(_pcm_tone(480))
    assert len(downsampled) == (160 * 2)

    ws_sent: list[dict[str, Any]] = []
    ws_events = iter(
        [
            json.dumps({"type": "conversation.item.input_audio_transcription.delta", "delta": "chest "}),
            json.dumps({"type": "conversation.item.input_audio_transcription.completed", "transcript": "chest tightness"}),
        ]
    )

    class _FakeWS:
        def send(self, raw: str) -> None:
            ws_sent.append(json.loads(raw))

        def recv(self, timeout: float = 5.0) -> str | None:
            return next(ws_events, None)

        def close(self) -> None:
            pass

    partials: list[str] = []
    rt = OpenAIRealtimeSTTSession(
        STTConfig(base_url="http://127.0.0.1:8080/v1"),
        api_key="k",
        on_partial=partials.append,
        ws_connect=lambda url, hdrs, to: _FakeWS(),
    )
    rt.push_audio(_pcm_tone(320))
    env = rt.finalize(timeout=5.0)
    assert env.success is True and env.text == "chest tightness"
    assert partials == ["chest "]
    assert any(m["type"] == "input_audio_buffer.commit" for m in ws_sent)

    # Transcriber hallucination filtering
    hal_stt = OpenAICompatSTT(
        api_key="k",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"text": "Thank you for watching."})),
    )
    transcriber = SpeechTranscriber(provider=hal_stt)
    hal_env = transcriber.transcribe(audio_in)
    assert hal_env.success is True and hal_env.filtered is True and hal_env.text == ""


def test_vad_voice_chat_session_and_tools_mode_gating(tmp_path: Path) -> None:
    # VAD pre-roll + onset + silence hangtime
    vad = VoiceActivityDetector(
        sample_rate=16000,
        frame_ms=20,
        rms_threshold=200.0,
        onset_frames=2,
        silence_duration_s=0.06,
        pre_roll_s=0.04,
    )
    frame_samples = 320  # 20ms @ 16kHz
    assert vad.feed(_pcm_silence(frame_samples)) is None
    assert vad.feed(_pcm_tone(frame_samples)) is None
    assert vad.feed(_pcm_tone(frame_samples)) is None  # onset achieved, still speaking
    assert vad.in_speech is True
    assert vad.feed(_pcm_silence(frame_samples)) is None
    assert vad.feed(_pcm_silence(frame_samples)) is None
    captured = vad.feed(_pcm_silence(frame_samples))
    assert captured is not None and len(captured) > frame_samples * 4

    with scoped_home(tmp_path / "voice_session_home"):
        cfg_comp = load_config().with_mode("companion")
        prompts_seen: list[str] = []

        def _llm_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            prompts_seen.append(body["messages"][-1]["content"])
            return httpx.Response(200, json=_ok_llm_payload("**Take 1 tablet** every 8 hours (BP < 140 mmHg)."))

        llm = OpenAICompatClient(LLMConfig(max_retries=0), transport=httpx.MockTransport(_llm_handler))
        stt_replies = iter(
            [
                "Thank you.",  # hallucination -> skipped
                "What is my dose?",  # normal turn
                "Take 1 tablet every 8 hours",  # self-echo -> skipped
                "stop",  # stop phrase -> terminates
            ]
        )
        stt = OpenAICompatSTT(
            api_key="k",
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"text": next(stt_replies)})),
        )
        tts = OpenAICompatTTS(
            TTSConfig(normalize_markdown=False),
            api_key="k",
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"ID3" + b"0" * 16)),
        )
        with AgentCore(cfg_comp, llm_client=llm) as comp_agent:
            sess = VoiceChatSession(comp_agent, stt, tts, output_dir=tmp_path / "tts_out")
            mark_speech_interrupted()
            o1 = sess.handle_pcm_utterance(_pcm_tone(640))
            o2 = sess.handle_pcm_utterance(_pcm_tone(640))
            o3 = sess.handle_pcm_utterance(_pcm_tone(640))
            o4 = sess.handle_pcm_utterance(_pcm_tone(640))

            assert o1.status == "ignored_hallucination"
            assert o2.status == "completed"
            assert o2.interrupted_previous is True
            assert SPEECH_INTERRUPTED_NOTE in prompts_seen[-1]
            assert "millimetres of mercury" in o2.spoken_text
            assert Path(o2.output_audio_path).exists()
            assert o3.status == "ignored_echo"
            assert o4.status == "stopped" and sess.stopped is True

        # data_synth refuses VoiceChatSession & blocks speech tools
        cfg_synth = load_config().with_mode("data_synth")
        with AgentCore(cfg_synth, llm_client=llm) as synth_agent:
            with pytest.raises(RuntimeError):
                VoiceChatSession(synth_agent, stt, tts)

    reg = ToolRegistry()
    register_speech_tools(reg, tts=tts, stt=stt)
    assert reg.dispatch("speech_status", {}, context={"mode": "data_synth"}).blocked is True
    status = reg.dispatch("speech_status", {}, context={"mode": "companion"})
    assert not status.blocked
    assert json.loads(status.output)["tts_provider"] == "openai_compat"
