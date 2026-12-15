"""Abstract speech synthesis (TTS) and transcription (STT) contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


class SpeechError(RuntimeError):
    """Base exception for speech synthesis and transcription failures."""


class AudioFormatError(SpeechError):
    """Raised when an audio payload is empty, corrupted, or has an unsupported container."""


class CommandProviderError(SpeechError):
    """Raised when rendering or executing a shell command speech provider fails."""


@dataclass(frozen=True)
class TTSResult:
    audio_path: str
    bytes_written: int
    provider: str
    container: str = ""
    duration_seconds: float | None = None
    chunks: int = 1


@dataclass(frozen=True)
class STTResult:
    text: str
    provider: str
    language: str = ""
    filtered_hallucination: bool = False
    segments: tuple[str, ...] = ()


@dataclass(frozen=True)
class AudioChunk:
    pcm_bytes: bytes
    sample_rate: int = 16000
    channels: int = 1
    is_final: bool = False


@dataclass(frozen=True)
class TranscriptEnvelope:
    success: bool
    text: str
    provider: str
    language: str = ""
    error: str = ""
    filtered: bool = False
    segments: tuple[str, ...] = ()

    @classmethod
    def ok(
        cls,
        text: str,
        *,
        provider: str,
        language: str = "",
        filtered: bool = False,
        segments: tuple[str, ...] = (),
    ) -> TranscriptEnvelope:
        return cls(
            success=True,
            text=text,
            provider=provider,
            language=language,
            filtered=filtered,
            segments=segments,
        )

    @classmethod
    def fail(
        cls,
        error: str,
        *,
        provider: str = "",
        language: str = "",
    ) -> TranscriptEnvelope:
        return cls(
            success=False,
            text="",
            provider=provider,
            language=language,
            error=error,
        )


class TTSProvider(ABC):
    name: str

    @abstractmethod
    def synthesize(self, text: str, output_path: str | Path, *, voice: str = "alloy") -> TTSResult:
        ...

    def warm(self) -> None:
        """Optional warm-up hook for local resident engines."""

    def release(self) -> None:
        """Optional release hook for unloading resident engines."""


class STTProvider(ABC):
    name: str

    @abstractmethod
    def transcribe(self, audio_path: str | Path, *, language: str = "") -> STTResult:
        ...

    def warm(self) -> None:
        """Optional warm-up hook for local resident engines."""

    def release(self) -> None:
        """Optional release hook for unloading resident engines."""


class StreamingTTSProvider(ABC):
    name: str
    sample_rate: int = 24000

    @abstractmethod
    def stream(self, text: str, *, voice: str | None = None) -> Iterator[bytes]:
        """Yield mono int16 little-endian PCM frames for a sentence."""


class StreamingSTTSession(ABC):
    @abstractmethod
    def push_audio(self, pcm: bytes) -> None:
        """Feed mono int16 little-endian PCM bytes into the live transcription stream."""

    @abstractmethod
    def finalize(self, timeout: float = 20.0) -> TranscriptEnvelope:
        """Finish audio input and wait for the final transcript envelope."""

    @abstractmethod
    def abort(self) -> None:
        """Cancel the live transcription session and clean up resources."""
