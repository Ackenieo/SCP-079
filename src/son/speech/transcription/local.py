"""Local STT backends: faster-whisper (CUDA->CPU fallback + idle unload) and shell commands."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from son.speech.base import STTProvider, STTResult, SpeechError
from son.speech.command_runner import (
    filter_command_env,
    render_command_template,
    run_command_provider,
)
from son.speech.transcription.audio import prepare_audio_for_stt, validate_audio_file

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_WHISPER_MODEL = "base"
_LOCAL_WHISPER_MODELS = frozenset(
    {
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large-v1",
        "large-v2",
        "large-v3",
        "turbo",
        "large-v3-turbo",
        "distil-small.en",
        "distil-medium.en",
        "distil-large-v2",
        "distil-large-v3",
    }
)
_LANGUAGE_ALIASES: dict[str, str] = {
    "繁体中文": "zh",
    "繁體中文": "zh",
    "简体中文": "zh",
    "簡體中文": "zh",
    "中文": "zh",
    "普通话": "zh",
    "english": "en",
}
_THREE_LETTER_CODES = frozenset({"haw", "yue"})


def normalize_stt_language(language: str | None) -> str | None:
    """Normalize *language* into a 2-letter (or ``haw``/``yue``) Whisper code, else ``None``."""
    if not isinstance(language, str) or not language.strip():
        return None
    raw = language.strip()
    alias = _LANGUAGE_ALIASES.get(raw) or _LANGUAGE_ALIASES.get(raw.casefold())
    if alias:
        return alias
    base = raw.casefold().replace("_", "-").split("-", 1)[0]
    if base.isascii() and base.isalpha() and (len(base) == 2 or base in _THREE_LETTER_CODES):
        return base
    return None


def normalize_local_whisper_model(model: str | None) -> str:
    """Map cloud-only STT model IDs cleanly to a local faster-whisper model name or path."""
    raw = (model or "").strip()
    if not raw:
        return DEFAULT_LOCAL_WHISPER_MODEL
    if Path(raw).exists():
        return raw
    lowered = raw.lower()
    if lowered in _LOCAL_WHISPER_MODELS:
        return lowered
    return DEFAULT_LOCAL_WHISPER_MODEL


def _looks_like_cuda_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("cuda", "cublas", "cudnn", "libcuda", "nvrtc", "gpu"))


def _default_faster_whisper_loader(model_name: str, *, device: str, compute_type: str) -> Any:
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SpeechError(
            "Local faster-whisper backend requires optional 'faster-whisper' package"
        ) from exc
    return WhisperModel(model_name, device=device, compute_type=compute_type)


class LocalWhisperSTT(STTProvider):
    """Local Whisper STT supporting ``faster_whisper`` (with CUDA->CPU fallback) or CLI binary."""

    name = "whisper"

    def __init__(
        self,
        binary: str = "whisper",
        *,
        backend: str = "auto",
        model: str = DEFAULT_LOCAL_WHISPER_MODEL,
        device: str = "auto",
        compute_type: str = "default",
        idle_unload_seconds: float = 0.0,
        timeout: float = 180.0,
        model_loader: Callable[..., Any] | None = None,
    ) -> None:
        self.binary = binary
        self.backend = backend.strip().lower()
        self.model = normalize_local_whisper_model(model)
        self.device = device
        self.compute_type = compute_type
        self.idle_unload_seconds = max(0.0, float(idle_unload_seconds))
        self.timeout = float(timeout)
        self._model_loader = model_loader
        self._lock = threading.Lock()
        self._cached_model: Any = None
        self._cached_device: str = ""
        self._unload_timer: threading.Timer | None = None

    @property
    def loaded_device(self) -> str:
        return self._cached_device

    def warm(self) -> None:
        if self.backend == "cli":
            return
        self._get_or_load_model()

    def release(self) -> None:
        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            self._cached_model = None
            self._cached_device = ""

    def _schedule_idle_unload(self) -> None:
        if self.idle_unload_seconds <= 0.0:
            return
        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
            t = threading.Timer(self.idle_unload_seconds, self.release)
            t.daemon = True
            t.start()
            self._unload_timer = t

    def _get_or_load_model(self) -> Any:
        with self._lock:
            if self._cached_model is not None:
                return self._cached_model
            loader = self._model_loader or _default_faster_whisper_loader
            try:
                model_obj = loader(self.model, device=self.device, compute_type=self.compute_type)
                used_device = self.device
            except Exception as exc:
                if self.device == "cpu" or not _looks_like_cuda_error(exc):
                    raise
                logger.warning("CUDA faster-whisper init failed (%s); falling back to CPU int8", exc)
                model_obj = loader(self.model, device="cpu", compute_type="int8")
                used_device = "cpu"
            self._cached_model = model_obj
            self._cached_device = used_device
            return model_obj

    def transcribe(self, audio_path: str | Path, *, language: str = "") -> STTResult:
        src = validate_audio_file(audio_path)
        prepared, is_temp = prepare_audio_for_stt(src)
        try:
            lang = normalize_stt_language(language) or ""
            use_fw = self.backend == "faster_whisper" or (
                self.backend == "auto" and self._model_loader is not None
            )
            if self.backend == "auto" and not use_fw:
                try:
                    import importlib.util

                    use_fw = importlib.util.find_spec("faster_whisper") is not None
                except Exception:
                    use_fw = False

            if use_fw:
                return self._transcribe_faster_whisper(prepared, language=lang)
            return self._transcribe_cli(prepared, language=lang)
        finally:
            if is_temp and prepared.exists():
                try:
                    prepared.unlink()
                except OSError:
                    pass

    def _transcribe_faster_whisper(self, path: Path, *, language: str) -> STTResult:
        try:
            model = self._get_or_load_model()
            segments_iter, info = model.transcribe(
                str(path),
                language=language or None,
                vad_filter=True,
                condition_on_previous_text=False,
            )
        except Exception as exc:
            if self._cached_device != "cpu" and _looks_like_cuda_error(exc):
                self.release()
                self.device = "cpu"
                self.compute_type = "int8"
                model = self._get_or_load_model()
                segments_iter, info = model.transcribe(
                    str(path),
                    language=language or None,
                    vad_filter=True,
                    condition_on_previous_text=False,
                )
            else:
                raise

        segs = [str(getattr(s, "text", "")).strip() for s in segments_iter]
        segs = [s for s in segs if s]
        self._schedule_idle_unload()
        detected_lang = str(getattr(info, "language", "") or language)
        return STTResult(
            text=" ".join(segs).strip(),
            provider=self.name,
            language=detected_lang,
            segments=tuple(segs),
        )

    def _transcribe_cli(self, path: Path, *, language: str) -> STTResult:
        exe = shutil.which(self.binary)
        if not exe:
            raise SpeechError(f"Local STT binary not found: {self.binary}")
        with tempfile.TemporaryDirectory(prefix="son_whisper_cli_") as tmp_dir:
            vars_map = {
                "exe": exe,
                "input_path": str(path),
                "output_dir": tmp_dir,
                "language": language,
            }
            if language:
                cmd = render_command_template(
                    "{exe} {input_path} --output_format txt --output_dir {output_dir} --language {language}",
                    vars_map,
                )
            else:
                cmd = render_command_template(
                    "{exe} {input_path} --output_format txt --output_dir {output_dir}",
                    vars_map,
                )
            res = run_command_provider(cmd, timeout=self.timeout)
            txt_file = Path(tmp_dir) / f"{path.stem}.txt"
            if txt_file.is_file():
                text = txt_file.read_text(encoding="utf-8", errors="replace").strip()
            else:
                text = res.stdout.strip()
        return STTResult(text=text, provider=self.name, language=language)


class CommandSTTProvider(STTProvider):
    """User-declared shell command template STT provider."""

    def __init__(
        self,
        command_template: str,
        *,
        name: str = "command_stt",
        model: str = "",
        timeout: float = 120.0,
        passthrough_env: Iterable[str] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.name = name
        self.command_template = command_template
        self.model = model
        self.timeout = float(timeout)
        self._env = filter_command_env(extra_env, passthrough_keys=passthrough_env)

    def transcribe(self, audio_path: str | Path, *, language: str = "") -> STTResult:
        src = validate_audio_file(audio_path)
        prepared, is_temp = prepare_audio_for_stt(src)
        try:
            with tempfile.TemporaryDirectory(prefix="son_cmd_stt_") as tmp_dir:
                cmd = render_command_template(
                    self.command_template,
                    {
                        "input_path": str(prepared),
                        "language": normalize_stt_language(language) or language,
                        "model": self.model,
                        "output_dir": tmp_dir,
                    },
                )
                res = run_command_provider(cmd, timeout=self.timeout, env=self._env)
                txt_candidates = list(Path(tmp_dir).glob("*.txt"))
                if txt_candidates:
                    text = txt_candidates[0].read_text(encoding="utf-8", errors="replace").strip()
                else:
                    text = res.stdout.strip()
            return STTResult(text=text, provider=self.name, language=language)
        finally:
            if is_temp and prepared.exists():
                try:
                    prepared.unlink()
                except OSError:
                    pass
