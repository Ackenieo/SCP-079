"""Speech TTS/STT tool registration."""

from __future__ import annotations

from typing import Any

from son.speech.base import STTProvider, TTSProvider
from son.speech.providers import OpenAICompatSTT, OpenAICompatTTS
from son.tools.registry import ToolRegistry, ToolSpec


def register_speech_tools(
    registry: ToolRegistry,
    *,
    tts: TTSProvider | None = None,
    stt: STTProvider | None = None,
) -> None:
    tts_impl = tts or OpenAICompatTTS()
    stt_impl = stt or OpenAICompatSTT()

    def _handle_tts(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        res = tts_impl.synthesize(
            args["text"],
            args["output_path"],
            voice=args.get("voice", "alloy"),
        )
        return {
            "success": True,
            "audio_path": res.audio_path,
            "bytes_written": res.bytes_written,
            "provider": res.provider,
        }

    def _handle_stt(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        res = stt_impl.transcribe(args["audio_path"], language=args.get("language", ""))
        return {"success": True, "text": res.text, "provider": res.provider}

    registry.register(
        ToolSpec(
            name="tts_speak",
            toolset="companion",
            description="Synthesize speech audio from text for medical companion reminders.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "output_path": {"type": "string"},
                    "voice": {"type": "string"},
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
            description="Transcribe spoken audio input into text.",
            parameters={
                "type": "object",
                "properties": {
                    "audio_path": {"type": "string"},
                    "language": {"type": "string"},
                },
                "required": ["audio_path"],
            },
            handler=_handle_stt,
            check_fn=lambda ctx: ctx.get("mode", "companion") == "companion",
        )
    )
