"""Abstract speech synthesis (TTS) and transcription (STT) provider contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TTSResult:
    audio_path: str
    bytes_written: int
    provider: str


@dataclass(frozen=True)
class STTResult:
    text: str
    provider: str


class TTSProvider(ABC):
    name: str

    @abstractmethod
    def synthesize(self, text: str, output_path: str | Path, *, voice: str = "alloy") -> TTSResult:
        ...


class STTProvider(ABC):
    name: str

    @abstractmethod
    def transcribe(self, audio_path: str | Path, *, language: str = "") -> STTResult:
        ...
