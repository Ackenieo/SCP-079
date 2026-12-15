"""Compatibility facade and provider builders over ``synthesis`` and ``transcription``."""

from __future__ import annotations

from son.config import STTConfig, TTSConfig
from son.speech.base import STTProvider, TTSProvider
from son.speech.synthesis.local import CommandTTSProvider, LocalPiperTTS
from son.speech.synthesis.openai_compat import OpenAICompatTTS
from son.speech.transcription.local import CommandSTTProvider, LocalWhisperSTT
from son.speech.transcription.openai_compat import OpenAICompatSTT
from son.speech.transcription.transcriber import build_stt_provider

LocalCLITTS = LocalPiperTTS
LocalCLISTT = LocalWhisperSTT


def build_tts_provider(config: TTSConfig | None = None) -> TTSProvider:
    """Instantiate configured TTS provider from ``TTSConfig``."""
    cfg = config or TTSConfig()
    if cfg.provider == "piper":
        return LocalPiperTTS(
            binary=cfg.binary,
            model_path=cfg.model_path,
        )
    if cfg.provider == "command":
        return CommandTTSProvider(
            cfg.command_template,
            model=cfg.model,
            voice=cfg.voice,
            speed=cfg.speed,
        )
    return OpenAICompatTTS(cfg)


__all__ = [
    "OpenAICompatTTS",
    "OpenAICompatSTT",
    "LocalPiperTTS",
    "LocalWhisperSTT",
    "LocalCLITTS",
    "LocalCLISTT",
    "CommandTTSProvider",
    "CommandSTTProvider",
    "build_tts_provider",
    "build_stt_provider",
]
