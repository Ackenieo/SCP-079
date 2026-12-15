"""Streaming TTS: SentenceChunker, interrupt latch, PCM chunk alignment, and speaker pipeline."""

from __future__ import annotations

import os
import queue
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import httpx

from son.config import TTSConfig
from son.llm import trust_env_for_url
from son.speech.base import SpeechError, StreamingTTSProvider, TTSProvider

SPEECH_INTERRUPTED_NOTE = "[Note: the user interrupted your previous spoken reply before it finished.]"
_INTERRUPT_TTL_S = 120.0
_interrupt_lock = threading.Lock()
_interrupted_at: float | None = None

_STREAM_SENTENCE_BYTE_CAP = 16 * 1024 * 1024
_THINK_TAGS = ("think", "reasoning", "thought", "reflection")
_THINK_NAMES = "|".join(re.escape(t) for t in _THINK_TAGS)
_THINK_BLOCK_RE = re.compile(rf"<({_THINK_NAMES})(?:\s[^>]*)?>.*?</\1>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(rf"<(?:{_THINK_NAMES})(?=[\s>]|$)", flags=re.IGNORECASE)

# Split after ASCII punctuation + whitespace, CJK terminal punctuation, or blank lines.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?:\s|\n)|(?<=[。！？])(?:\s*)|(?:\n\n)")


def mark_speech_interrupted(*, now: float | None = None) -> None:
    global _interrupted_at
    with _interrupt_lock:
        _interrupted_at = time.monotonic() if now is None else float(now)


def take_speech_interrupted(*, ttl_s: float = _INTERRUPT_TTL_S, now: float | None = None) -> bool:
    global _interrupted_at
    with _interrupt_lock:
        at = _interrupted_at
        _interrupted_at = None
    if at is None:
        return False
    cur = time.monotonic() if now is None else float(now)
    return (cur - at) < ttl_s


class SentenceChunker:
    """Incremental sentence splitter for streamed LLM deltas, hiding think blocks cleanly."""

    def __init__(self, min_len: int = 12) -> None:
        self.min_len = max(1, int(min_len))
        self.buf = ""

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self.buf = _THINK_BLOCK_RE.sub("", self.buf + delta)
        if _THINK_OPEN_RE.search(self.buf):
            return []

        emitted: list[str] = []
        start = 0
        for match in _SENTENCE_BOUNDARY_RE.finditer(self.buf):
            end = match.end()
            segment = self.buf[start:end].strip()
            if len(segment) < self.min_len:
                continue
            emitted.append(segment)
            start = end
        if start:
            self.buf = self.buf[start:]
        return emitted

    def flush(self) -> list[str]:
        rem = _THINK_BLOCK_RE.sub("", self.buf)
        open_m = _THINK_OPEN_RE.search(rem)
        if open_m:
            rem = rem[: open_m.start()]
        self.buf = ""
        cleaned = rem.strip()
        return [cleaned] if cleaned else []


def align_int16_chunks(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Ensure every yielded chunk contains an even number of bytes for int16 PCM playback."""
    carry = b""
    for raw in chunks:
        if not raw:
            continue
        data = carry + raw
        even_len = len(data) - (len(data) % 2)
        if even_len:
            yield data[:even_len]
        carry = data[even_len:]


class StreamingTTSRegistry:
    """Table-driven registry mapping provider names to StreamingTTSProvider classes."""

    def __init__(self) -> None:
        self._builders: dict[str, type[StreamingTTSProvider]] = {}

    def register(self, name: str, cls: type[StreamingTTSProvider]) -> None:
        self._builders[name.strip().lower()] = cls

    def get(self, name: str) -> type[StreamingTTSProvider] | None:
        return self._builders.get(name.strip().lower())

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders))


streaming_tts_registry = StreamingTTSRegistry()


class OpenAICompatStreamingTTS(StreamingTTSProvider):
    """Stream int16 mono PCM frames directly from an OpenAI-compatible ``/audio/speech`` endpoint."""

    name = "openai_compat"
    sample_rate = 24000

    def __init__(
        self,
        config: TTSConfig | None = None,
        *,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        byte_cap: int = _STREAM_SENTENCE_BYTE_CAP,
    ) -> None:
        self.config = config or TTSConfig()
        key_env = getattr(self.config, "api_key_env", "OPENAI_API_KEY")
        self.api_key = api_key if api_key is not None else os.environ.get(key_env, "")
        self._transport = transport
        self.byte_cap = byte_cap

    def stream(self, text: str, *, voice: str | None = None) -> Iterator[bytes]:
        if not text.strip():
            return
        url = f"{self.config.base_url.rstrip('/')}/audio/speech"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "voice": voice or self.config.voice,
            "input": text,
            "response_format": "pcm",
        }
        speed = getattr(self.config, "speed", 1.0)
        if speed and speed != 1.0:
            payload["speed"] = speed

        def _raw_iter() -> Iterator[bytes]:
            total = 0
            with httpx.Client(
                timeout=30.0,
                transport=self._transport,
                trust_env=trust_env_for_url(url),
            ) as client:
                with client.stream("POST", url, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes(chunk_size=4096):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > self.byte_cap:
                            raise SpeechError(
                                f"Streaming TTS exceeded {self.byte_cap} byte per-sentence cap"
                            )
                        yield chunk

        yield from align_int16_chunks(_raw_iter())


streaming_tts_registry.register("openai_compat", OpenAICompatStreamingTTS)


class SyncToStreamAdapter(StreamingTTSProvider):
    """Wrap any synchronous ``TTSProvider`` to synthesize per-sentence buffers incrementally."""

    def __init__(self, provider: TTSProvider, *, sample_rate: int = 24000) -> None:
        self.provider = provider
        self.name = provider.name
        self.sample_rate = sample_rate

    def stream(self, text: str, *, voice: str | None = None) -> Iterator[bytes]:
        if not text.strip():
            return
        with tempfile.TemporaryDirectory(prefix="son_tts_stream_") as tmp_dir:
            out_path = Path(tmp_dir) / "sentence.wav"
            self.provider.synthesize(text, out_path, voice=voice or "alloy")
            raw = out_path.read_bytes()
        # Strip standard 44-byte WAV RIFF header if present so callers receive raw audio frames.
        if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            raw = raw[44:]
        yield from align_int16_chunks([raw])


def _default_sounddevice_sink(pcm: bytes, sample_rate: int) -> None:
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SpeechError(
            "Local speaker playback requires optional 'sounddevice' and 'numpy' packages"
        ) from exc
    samples = np.frombuffer(pcm, dtype=np.int16)
    sd.play(samples, samplerate=sample_rate, blocking=True)


class SpeakerPlaybackPipeline:
    """Asynchronous sentence queue connecting ``SentenceChunker`` to a streaming PCM sink."""

    def __init__(
        self,
        streamer: StreamingTTSProvider,
        *,
        voice: str | None = None,
        min_len: int = 12,
        audio_sink: Callable[[bytes, int], Any] | None = None,
        on_stop_sink: Callable[[], None] | None = None,
    ) -> None:
        self.streamer = streamer
        self.voice = voice
        self.chunker = SentenceChunker(min_len=min_len)
        self.audio_sink = audio_sink or _default_sounddevice_sink
        self.on_stop_sink = on_stop_sink
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._spoken_sentences: list[str] = []
        self._worker = threading.Thread(target=self._run, name="son-tts-speaker", daemon=True)
        self._worker.start()

    @property
    def spoken_text(self) -> str:
        return " ".join(self._spoken_sentences)

    def feed_delta(self, delta: str) -> list[str]:
        if self._stop_event.is_set():
            return []
        sentences = self.chunker.feed(delta)
        for s in sentences:
            self._queue.put(s)
        return sentences

    def finish(self, timeout: float = 30.0) -> None:
        if not self._stop_event.is_set():
            for s in self.chunker.flush():
                self._queue.put(s)
        self._queue.put(None)
        self._worker.join(timeout=timeout)

    def stop(self) -> None:
        self._stop_event.set()
        mark_speech_interrupted()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self.on_stop_sink is not None:
            self.on_stop_sink()
        self._queue.put(None)
        self._worker.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None or self._stop_event.is_set():
                return
            self._spoken_sentences.append(item)
            for pcm_chunk in self.streamer.stream(item, voice=self.voice):
                if self._stop_event.is_set():
                    return
                if pcm_chunk:
                    self.audio_sink(pcm_chunk, self.streamer.sample_rate)
