"""Speech TTS/STT/status tool registration gated strictly to companion mode."""

from __future__ import annotations

import shutil
from typing import Any

from son.config import SpeechConfig
from son.speech.base import STTProvider, TTSProvider
from son.speech.providers import build_stt_provider, build_tts_provider
from son.speech.synthesis.lifecycle import default_tts_lease_manager
from son.speech.synthesis.text_normalize import prepare_spoken_text
from son.speech.transcript_guard import is_whisper_hallucination
from son.tools.registry import ToolRegistry, ToolSpec


def register_speech_tools(
    registry: ToolRegistry,
    *,
    config: SpeechConfig | None = None,
    tts: TTSProvider | None = None,
    stt: STTProvider | None = None,
) -> None:
    cfg = config or SpeechConfig()
    tts_impl = tts or build_tts_provider(cfg.tts)
    stt_impl = stt or build_stt_provider(cfg.stt)

    def _handle_tts(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        text = str(args["text"])
        normalize = bool(args.get("normalize", cfg.tts.normalize_markdown))
        spoken_text = prepare_spoken_text(text) if normalize else text
        voice = str(args.get("voice") or cfg.tts.voice)
        try:
            res = tts_impl.synthesize(
                spoken_text,
                args["output_path"],
                voice=voice,
                normalize=False,
                delivery_profile=args.get("delivery_profile"),
                repair_extension=bool(args.get("repair_extension", False)),
            )
        except TypeError:
            res = tts_impl.synthesize(spoken_text, args["output_path"], voice=voice)
        return {
            "success": True,
            "audio_path": res.audio_path,
            "bytes_written": res.bytes_written,
            "provider": res.provider,
            "container": res.container,
            "chunks": res.chunks,
        }

    def _handle_stt(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        res = stt_impl.transcribe(args["audio_path"], language=str(args.get("language", "")))
        filter_hal = bool(args.get("filter_hallucinations", cfg.stt.filter_hallucinations))
        filtered = filter_hal and is_whisper_hallucination(res.text)
        return {
            "success": True,
            "text": "" if filtered else res.text,
            "provider": res.provider,
            "language": res.language,
            "filtered_hallucination": filtered,
            "segments": list(res.segments),
        }

    def _handle_status(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del args, ctx
        return {
            "success": True,
            "tts_provider": tts_impl.name,
            "stt_provider": stt_impl.name,
            "tts_streaming": cfg.tts.streaming,
            "stt_streaming": cfg.stt.streaming,
            "active_tts_leases": sorted(default_tts_lease_manager.active_leases),
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "ffprobe_available": shutil.which("ffprobe") is not None,
        }

    registry.register(
        ToolSpec(
            name="tts_speak",
            toolset="companion",
            description="Synthesize spoken audio from text (normalizes Markdown & supports platform profiles).",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "output_path": {"type": "string"},
                    "voice": {"type": "string"},
                    "normalize": {"type": "boolean"},
                    "delivery_profile": {"type": "string"},
                    "repair_extension": {"type": "boolean"},
                },
                "required": ["text", "output_path"],
            },
            handler=_handle_tts,
            check_fn=lambda ctx: ctx.get("mode", "companion") == "companion",
        )
    )
    registry.register(
        ToolSpec(
            name="stt_transcribe",
            toolset="companion",
            description="Transcribe spoken audio input into text with optional silence/hallucination filtering.",
            parameters={
                "type": "object",
                "properties": {
                    "audio_path": {"type": "string"},
                    "language": {"type": "string"},
                    "filter_hallucinations": {"type": "boolean"},
                },
                "required": ["audio_path"],
            },
            handler=_handle_stt,
            check_fn=lambda ctx: ctx.get("mode", "companion") == "companion",
        )
    )
    registry.register(
        ToolSpec(
            name="speech_status",
            toolset="companion",
            description="Inspect configured speech providers, active TTS leases, and audio tooling status.",
            parameters={"type": "object", "properties": {}},
            handler=_handle_status,
            check_fn=lambda ctx: ctx.get("mode", "companion") == "companion",
        )
    )
