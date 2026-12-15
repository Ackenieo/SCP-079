"""OpenAI-compatible TTS backend with long-form chunking, format fallback, and container repair."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import httpx

from son.config import TTSConfig
from son.llm import trust_env_for_url
from son.speech.base import SpeechError, TTSProvider, TTSResult
from son.speech.container import repair_audio_extension, sniff_audio_ext, sniff_file_container
from son.speech.synthesis.delivery import (
    concat_audio_files,
    get_delivery_profile,
    resolve_max_text_length,
    split_text_for_tts,
)
from son.speech.synthesis.text_normalize import prepare_spoken_text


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
        key_env = getattr(self.config, "api_key_env", "OPENAI_API_KEY")
        self.api_key = api_key if api_key is not None else os.environ.get(key_env, "")
        self._transport = transport

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        voice: str | None = None,
        normalize: bool | None = None,
        response_format: str | None = None,
        delivery_profile: str | None = None,
        repair_extension: bool = False,
    ) -> TTSResult:
        use_normalize = (
            bool(getattr(self.config, "normalize_markdown", False))
            if normalize is None
            else bool(normalize)
        )
        spoken = prepare_spoken_text(text) if use_normalize else str(text)
        if not spoken.strip():
            raise SpeechError("Cannot synthesize empty TTS text")

        max_chars = resolve_max_text_length(
            self.name,
            getattr(self.config, "max_text_length", None),
        )
        chunks = split_text_for_tts(spoken, max_chars=max_chars)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        chosen_voice = voice or self.config.voice
        fmt = response_format or getattr(self.config, "response_format", "") or out.suffix.lstrip(".")

        if len(chunks) == 1 and not delivery_profile:
            data = self._synthesize_chunk(chunks[0], voice=chosen_voice, response_format=fmt)
            out.write_bytes(data)
        else:
            profile = get_delivery_profile(delivery_profile) if delivery_profile else None
            chunk_ext = f".{fmt}" if fmt else (out.suffix or ".mp3")
            with tempfile.TemporaryDirectory(prefix="son_tts_chunks_") as tmp_dir:
                part_paths: list[Path] = []
                for idx, chunk in enumerate(chunks):
                    chunk_bytes = self._synthesize_chunk(chunk, voice=chosen_voice, response_format=fmt)
                    real_ext = sniff_audio_ext(chunk_bytes, fallback_ext=chunk_ext)
                    part = Path(tmp_dir) / f"part_{idx:04d}{real_ext}"
                    part.write_bytes(chunk_bytes)
                    part_paths.append(part)
                concat_audio_files(part_paths, out, profile=profile)

        final_path = repair_audio_extension(out) if repair_extension else out
        container = sniff_file_container(final_path) or ""
        return TTSResult(
            audio_path=str(final_path),
            bytes_written=final_path.stat().st_size,
            provider=self.name,
            container=container,
            chunks=len(chunks),
        )

    def _synthesize_chunk(self, text: str, *, voice: str, response_format: str) -> bytes:
        url = f"{self.config.base_url.rstrip('/')}/audio/speech"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "voice": voice,
            "input": text,
        }
        if response_format:
            payload["response_format"] = response_format
        speed = getattr(self.config, "speed", 1.0)
        if speed and speed != 1.0:
            payload["speed"] = speed

        with httpx.Client(
            timeout=30.0,
            transport=self._transport,
            trust_env=trust_env_for_url(url),
        ) as client:
            resp = client.post(url, json=payload, headers=headers)
            if (
                resp.status_code in (400, 422)
                and "response_format" in payload
                and "format" in resp.text.lower()
            ):
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                resp = client.post(url, json=fallback_payload, headers=headers)
            resp.raise_for_status()
            return resp.content
