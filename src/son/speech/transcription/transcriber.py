"""Unified STT orchestration facade with preprocessing, chunking, hooks, and hallucination guard."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from son.config import STTConfig
from son.speech.base import STTProvider, TranscriptEnvelope
from son.speech.transcript_guard import is_whisper_hallucination
from son.speech.transcription.local import CommandSTTProvider, LocalWhisperSTT
from son.speech.transcription.openai_compat import OpenAICompatSTT


def build_stt_provider(config: STTConfig | None = None) -> STTProvider:
    """Instantiate configured STT provider from ``STTConfig``."""
    cfg = config or STTConfig()
    if cfg.provider == "whisper":
        return LocalWhisperSTT(
            binary=getattr(cfg, "binary", "whisper"),
            backend=getattr(cfg, "local_backend", "auto"),
            model=getattr(cfg, "local_model", "base"),
            device=getattr(cfg, "device", "auto"),
            compute_type=getattr(cfg, "compute_type", "default"),
            idle_unload_seconds=getattr(cfg, "idle_unload_seconds", 0.0),
        )
    if cfg.provider == "command":
        template = getattr(cfg, "command_template", "")
        return CommandSTTProvider(template, model=cfg.model)
    return OpenAICompatSTT(cfg)


class SpeechTranscriber:
    """High-level STT orchestrator applying pre-hooks, provider dispatch, and hallucination filtering."""

    def __init__(
        self,
        config: STTConfig | None = None,
        *,
        provider: STTProvider | None = None,
        pre_transcribe_hook: Callable[[Path, str], TranscriptEnvelope | None] | None = None,
    ) -> None:
        self.config = config or STTConfig()
        self.provider = provider or build_stt_provider(self.config)
        self.pre_transcribe_hook = pre_transcribe_hook

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "",
        filter_hallucinations: bool | None = None,
    ) -> TranscriptEnvelope:
        p = Path(audio_path)
        if self.pre_transcribe_hook is not None:
            override = self.pre_transcribe_hook(p, language)
            if override is not None:
                return override
        try:
            res = self.provider.transcribe(p, language=language)
        except Exception as exc:
            return TranscriptEnvelope.fail(
                str(exc),
                provider=self.provider.name,
                language=language,
            )

        use_filter = (
            bool(getattr(self.config, "filter_hallucinations", True))
            if filter_hallucinations is None
            else bool(filter_hallucinations)
        )
        if use_filter and is_whisper_hallucination(res.text):
            return TranscriptEnvelope.ok(
                "",
                provider=res.provider,
                language=res.language or language,
                filtered=True,
                segments=(),
            )
        return TranscriptEnvelope.ok(
            res.text,
            provider=res.provider,
            language=res.language or language,
            filtered=False,
            segments=res.segments,
        )
