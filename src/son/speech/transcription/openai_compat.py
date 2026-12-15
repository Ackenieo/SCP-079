"""OpenAI-compatible STT backend with container MIME sniffing and oversized chunking."""

from __future__ import annotations

import os
from pathlib import Path

import httpx

from son.config import STTConfig
from son.llm import trust_env_for_url
from son.speech.base import STTProvider, STTResult
from son.speech.container import CONTAINER_TO_MIME, sniff_file_container
from son.speech.transcription.audio import prepare_audio_for_stt, validate_audio_file
from son.speech.transcription.chunking import (
    exceeds_upload_limit,
    transcribe_oversized,
    upload_limit,
)


class OpenAICompatSTT(STTProvider):
    name = "openai_compat"

    def __init__(
        self,
        config: STTConfig | None = None,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        auto_chunk: bool = True,
    ) -> None:
        self.config = config or STTConfig()
        key_env = getattr(self.config, "api_key_env", "OPENAI_API_KEY")
        self.api_key = api_key if api_key is not None else os.environ.get(key_env, "")
        self._transport = transport
        self.auto_chunk = auto_chunk

    def transcribe(self, audio_path: str | Path, *, language: str = "") -> STTResult:
        src = validate_audio_file(audio_path)
        prepared, is_temp = prepare_audio_for_stt(src)
        try:
            max_bytes = getattr(self.config, "max_upload_bytes", None)
            limit = upload_limit(self.name, self.config.model, max_bytes_override=max_bytes)
            if self.auto_chunk and exceeds_upload_limit(prepared, limit):
                return transcribe_oversized(
                    prepared,
                    limit,
                    lambda seg: self._transcribe_single(seg, language=language),
                )
            return self._transcribe_single(prepared, language=language)
        finally:
            if is_temp and prepared.exists():
                try:
                    prepared.unlink()
                except OSError:
                    pass

    def _transcribe_single(self, path: Path, *, language: str = "") -> STTResult:
        url = f"{self.config.base_url.rstrip('/')}/audio/transcriptions"
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data: dict[str, str] = {"model": self.config.model}
        if language:
            data["language"] = language

        container = sniff_file_container(path)
        mime = CONTAINER_TO_MIME.get(container or "", "application/octet-stream")

        with httpx.Client(
            timeout=60.0,
            transport=self._transport,
            trust_env=trust_env_for_url(url),
        ) as client:
            with path.open("rb") as fh:
                resp = client.post(
                    url,
                    data=data,
                    files={"file": (path.name, fh, mime)},
                    headers=headers,
                )
            resp.raise_for_status()
            payload = resp.json()

        return STTResult(
            text=str(payload.get("text", "")),
            provider=self.name,
            language=str(payload.get("language", language) or language),
        )
