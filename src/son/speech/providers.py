"""OpenAI-compatible and local CLI speech TTS/STT providers."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import httpx

from son.config import STTConfig, TTSConfig
from son.speech.base import STTProvider, STTResult, TTSProvider, TTSResult


class OpenAICompatTTS(TTSProvider):
    name = "openai_compat"

    def __init__(
        self,
        config: TTSConfig | None = None,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or TTSConfig()
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._transport = transport

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        voice: str | None = None,
    ) -> TTSResult:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"{self.config.base_url.rstrip('/')}/audio/speech"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.config.model,
            "voice": voice or self.config.voice,
            "input": text,
        }
        with httpx.Client(timeout=30.0, transport=self._transport) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.content
        out.write_bytes(data)
        return TTSResult(audio_path=str(out), bytes_written=len(data), provider=self.name)


class OpenAICompatSTT(STTProvider):
    name = "openai_compat"

    def __init__(
        self,
        config: STTConfig | None = None,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or STTConfig()
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._transport = transport

    def transcribe(self, audio_path: str | Path, *, language: str = "") -> STTResult:
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(f"Audio file not found: {src}")
        url = f"{self.config.base_url.rstrip('/')}/audio/transcriptions"
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data: dict[str, str] = {"model": self.config.model}
        if language:
            data["language"] = language
        with httpx.Client(timeout=60.0, transport=self._transport) as client:
            with src.open("rb") as fh:
                resp = client.post(
                    url,
                    data=data,
                    files={"file": (src.name, fh, "application/octet-stream")},
                    headers=headers,
                )
            resp.raise_for_status()
            payload = resp.json()
        return STTResult(text=str(payload.get("text", "")), provider=self.name)


class LocalCLITTS(TTSProvider):
    name = "piper"

    def __init__(self, binary: str = "piper", model_path: str = "") -> None:
        self.binary = binary
        self.model_path = model_path

    def synthesize(self, text: str, output_path: str | Path, *, voice: str = "alloy") -> TTSResult:
        del voice
        exe = shutil.which(self.binary)
        if not exe:
            raise RuntimeError(f"Local TTS binary not found: {self.binary}")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [exe, "--output_file", str(out)]
        if self.model_path:
            cmd.extend(["--model", self.model_path])
        subprocess.run(cmd, input=text, text=True, encoding="utf-8", check=True)
        return TTSResult(audio_path=str(out), bytes_written=out.stat().st_size, provider=self.name)


class LocalCLISTT(STTProvider):
    name = "whisper"

    def __init__(self, binary: str = "whisper") -> None:
        self.binary = binary

    def transcribe(self, audio_path: str | Path, *, language: str = "") -> STTResult:
        exe = shutil.which(self.binary)
        if not exe:
            raise RuntimeError(f"Local STT binary not found: {self.binary}")
        cmd = [exe, str(audio_path), "--output_format", "txt"]
        if language:
            cmd.extend(["--language", language])
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
        return STTResult(text=proc.stdout.strip(), provider=self.name)
