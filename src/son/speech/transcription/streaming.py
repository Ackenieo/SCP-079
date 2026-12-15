"""Live streaming STT: PCM resampler and worker-threaded OpenAI Realtime transcription session."""

from __future__ import annotations

import base64
import contextvars
import json
import os
import queue
import threading
from array import array
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from son.config import STTConfig
from son.speech.base import SpeechError, StreamingSTTSession, TranscriptEnvelope

INPUT_SAMPLE_RATE = 16000
OPENAI_REALTIME_SAMPLE_RATE = 24000
DEFAULT_OPENAI_STREAMING_MODEL = "gpt-4o-mini-transcribe"

PartialCallback = Callable[[str], None]
WebSocketFactory = Callable[[str, dict[str, str], float], Any]


class PCMResampler:
    """Stateful mono int16 little-endian sample rate converter (stdlib ``array`` only)."""

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self.src = max(1, int(src_rate))
        self.dst = max(1, int(dst_rate))
        self._pos = 0.0
        self._carry = array("h")

    def __call__(self, pcm: bytes) -> bytes:
        if self.src == self.dst or not pcm:
            return pcm
        usable_bytes = len(pcm) - (len(pcm) % 2)
        if usable_bytes <= 0:
            return b""
        samples = array("h")
        samples.frombytes(pcm[:usable_bytes])
        data = self._carry + samples
        if len(data) < 2 and self.src < self.dst:
            self._carry = data
            return b""

        if self.src > self.dst and self.src % self.dst == 0:
            step = self.src // self.dst
            usable = len(data) - (len(data) % step)
            out = array("h", (sum(data[i : i + step]) // step for i in range(0, usable, step)))
            self._carry = data[usable:]
            return out.tobytes()

        ratio = self.src / self.dst
        out = array("h")
        pos = self._pos
        last = len(data) - 1
        while pos < last:
            idx = int(pos)
            frac = pos - idx
            val = int(round(data[idx] + (data[idx + 1] - data[idx]) * frac))
            out.append(max(-32768, min(32767, val)))
            pos += ratio
        consumed = min(last, int(pos))
        self._carry = data[consumed:]
        self._pos = pos - consumed
        return out.tobytes()


class BaseStreamingSTTSession(StreamingSTTSession):
    """Queue-backed worker-thread lifecycle shared by streaming STT transports."""

    def __init__(
        self,
        *,
        on_partial: PartialCallback | None = None,
        provider_name: str = "streaming_stt",
        language: str = "",
        max_queue_chunks: int = 256,
    ) -> None:
        self.on_partial = on_partial
        self.provider_name = provider_name
        self.language = language
        self._queue: queue.Queue[bytes | object] = queue.Queue(maxsize=max_queue_chunks)
        self._stop_sentinel = object()
        self._abort_event = threading.Event()
        self._done_event = threading.Event()
        self._result: TranscriptEnvelope | None = None
        self._ctx = contextvars.copy_context()
        self._worker = threading.Thread(
            target=lambda: self._ctx.run(self._worker_entry),
            name=f"son-stt-{provider_name}",
            daemon=True,
        )
        self._started = False

    def start(self) -> BaseStreamingSTTSession:
        if not self._started:
            self._started = True
            self._worker.start()
        return self

    def push_audio(self, pcm: bytes) -> None:
        if not self._started:
            self.start()
        if self._abort_event.is_set() or self._done_event.is_set() or not pcm:
            return
        self._queue.put(pcm)

    def finalize(self, timeout: float = 20.0) -> TranscriptEnvelope:
        if not self._started:
            return TranscriptEnvelope.ok("", provider=self.provider_name, language=self.language)
        self._queue.put(self._stop_sentinel)
        if not self._done_event.wait(timeout=timeout):
            self.abort()
            return TranscriptEnvelope.fail(
                f"Streaming STT timed out after {timeout:.1f}s",
                provider=self.provider_name,
                language=self.language,
            )
        self._worker.join(timeout=2.0)
        return self._result or TranscriptEnvelope.fail(
            "Streaming STT produced no result",
            provider=self.provider_name,
            language=self.language,
        )

    def abort(self) -> None:
        self._abort_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(self._stop_sentinel)
        except queue.Full:
            pass
        if self._started:
            self._worker.join(timeout=2.0)

    def _emit_partial(self, text: str) -> None:
        if text and self.on_partial is not None and not self._abort_event.is_set():
            self.on_partial(text)

    def _worker_entry(self) -> None:
        try:
            self._result = self._run_session()
        except Exception as exc:
            self._result = TranscriptEnvelope.fail(
                str(exc),
                provider=self.provider_name,
                language=self.language,
            )
        finally:
            self._done_event.set()

    def _run_session(self) -> TranscriptEnvelope:
        raise NotImplementedError


def _http_base_to_ws_realtime_url(base_url: str, *, model: str) -> str:
    parts = urlsplit(base_url.rstrip("/"))
    scheme = "wss" if parts.scheme == "https" else "ws"
    path = parts.path.rstrip("/") + f"/realtime?intent=transcription&model={model}"
    return urlunsplit((scheme, parts.netloc, path, "", ""))


def _default_websocket_connect(url: str, headers: dict[str, str], timeout: float) -> Any:
    try:
        from websockets.sync.client import connect  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SpeechError(
            "OpenAI Realtime streaming STT requires optional 'websockets' package"
        ) from exc
    return connect(url, additional_headers=headers, open_timeout=timeout)


class OpenAIRealtimeSTTSession(BaseStreamingSTTSession):
    """Stream 16 kHz PCM resampled to 24 kHz over an OpenAI Realtime transcription socket."""

    def __init__(
        self,
        config: STTConfig | None = None,
        *,
        api_key: str | None = None,
        language: str = "",
        on_partial: PartialCallback | None = None,
        ws_connect: WebSocketFactory | None = None,
        connect_timeout: float = 10.0,
    ) -> None:
        self.config = config or STTConfig()
        key_env = getattr(self.config, "api_key_env", "OPENAI_API_KEY")
        self.api_key = api_key if api_key is not None else os.environ.get(key_env, "")
        self._ws_connect = ws_connect or _default_websocket_connect
        self._connect_timeout = float(connect_timeout)
        self._resampler = PCMResampler(INPUT_SAMPLE_RATE, OPENAI_REALTIME_SAMPLE_RATE)
        super().__init__(
            on_partial=on_partial,
            provider_name="openai_realtime",
            language=language,
        )

    def _run_session(self) -> TranscriptEnvelope:
        model = getattr(self.config, "streaming_model", "") or DEFAULT_OPENAI_STREAMING_MODEL
        ws_url = _http_base_to_ws_realtime_url(self.config.base_url, model=model)
        headers: dict[str, str] = {"OpenAI-Beta": "realtime=v1"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        ws = self._ws_connect(ws_url, headers, self._connect_timeout)
        partial_buf: list[str] = []
        completed_segments: list[str] = []

        try:
            session_cfg: dict[str, Any] = {
                "type": "transcription_session.update",
                "session": {
                    "input_audio_format": "pcm16",
                    "input_audio_transcription": {"model": model},
                },
            }
            if self.language:
                session_cfg["session"]["input_audio_transcription"]["language"] = self.language
            ws.send(json.dumps(session_cfg))

            while not self._abort_event.is_set():
                item = self._queue.get()
                if item is self._stop_sentinel:
                    break
                pcm24 = self._resampler(bytes(item))  # type: ignore[arg-type]
                if not pcm24:
                    continue
                ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm24).decode("ascii"),
                        }
                    )
                )

            if self._abort_event.is_set():
                return TranscriptEnvelope.fail(
                    "Streaming STT aborted",
                    provider=self.provider_name,
                    language=self.language,
                )

            ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

            while True:
                try:
                    raw_msg = ws.recv(timeout=5.0)
                except TypeError:
                    raw_msg = ws.recv()
                except TimeoutError:
                    break
                if raw_msg is None:
                    break
                event = json.loads(raw_msg) if isinstance(raw_msg, str) else raw_msg
                etype = str(event.get("type", ""))
                if etype == "conversation.item.input_audio_transcription.delta":
                    delta = str(event.get("delta", ""))
                    if delta:
                        partial_buf.append(delta)
                        self._emit_partial("".join(partial_buf))
                elif etype == "conversation.item.input_audio_transcription.completed":
                    transcript = str(event.get("transcript", "")).strip()
                    if transcript:
                        completed_segments.append(transcript)
                    break
                elif etype == "error":
                    err = event.get("error", {})
                    msg = err.get("message", str(event)) if isinstance(err, dict) else str(err)
                    return TranscriptEnvelope.fail(
                        f"Realtime STT error: {msg}",
                        provider=self.provider_name,
                        language=self.language,
                    )
        finally:
            close_fn = getattr(ws, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        final_text = " ".join(completed_segments).strip() or "".join(partial_buf).strip()
        return TranscriptEnvelope.ok(
            final_text,
            provider=self.provider_name,
            language=self.language,
            segments=tuple(completed_segments) if completed_segments else ((final_text,) if final_text else ()),
        )
