"""Local on-device (Piper) and user shell command TTS backends with warm/release lifecycle."""

from __future__ import annotations

import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from son.speech.base import SpeechError, TTSProvider, TTSResult
from son.speech.command_runner import (
    filter_command_env,
    render_command_template,
    run_command_provider,
)
from son.speech.container import repair_audio_extension, sniff_file_container
from son.speech.synthesis.delivery import concat_audio_files, resolve_max_text_length, split_text_for_tts
from son.speech.synthesis.text_normalize import prepare_spoken_text


class LocalPiperTTS(TTSProvider):
    """Local Piper TTS supporting either CLI binary execution or optional ``piper`` Python voice cache."""

    name = "piper"

    def __init__(
        self,
        binary: str = "piper",
        model_path: str = "",
        *,
        timeout: float = 120.0,
        voice_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.binary = binary
        self.model_path = model_path
        self.timeout = float(timeout)
        self._voice_loader = voice_loader
        self._cache_lock = threading.Lock()
        self._loaded_voice: Any = None

    def warm(self) -> None:
        if self._voice_loader is None and not self.model_path:
            return
        with self._cache_lock:
            if self._loaded_voice is not None:
                return
            if self._voice_loader is not None:
                self._loaded_voice = self._voice_loader(self.model_path)
                return
            try:
                from piper.voice import PiperVoice  # type: ignore[import-not-found]
            except ImportError:
                return
            self._loaded_voice = PiperVoice.load(self.model_path)

    def release(self) -> None:
        with self._cache_lock:
            self._loaded_voice = None

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        voice: str = "alloy",
        normalize: bool = False,
        repair_extension: bool = False,
    ) -> TTSResult:
        del voice
        spoken = prepare_spoken_text(text) if normalize else str(text)
        if not spoken.strip():
            raise SpeechError("Cannot synthesize empty TTS text")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        chunks = split_text_for_tts(spoken, max_chars=resolve_max_text_length(self.name))

        # Prefer cached Python PiperVoice when available / injected.
        if self._voice_loader is not None or self._loaded_voice is not None:
            self.warm()
            with self._cache_lock:
                pv = self._loaded_voice
            if pv is not None:
                self._synthesize_with_python_voice(pv, chunks, out)
                final_path = repair_audio_extension(out) if repair_extension else out
                return TTSResult(
                    audio_path=str(final_path),
                    bytes_written=final_path.stat().st_size,
                    provider=self.name,
                    container=sniff_file_container(final_path) or "",
                    chunks=len(chunks),
                )

        exe = shutil.which(self.binary)
        if not exe:
            raise SpeechError(f"Local TTS binary not found: {self.binary}")

        if len(chunks) == 1:
            self._run_piper_cli(exe, chunks[0], out)
        else:
            with tempfile.TemporaryDirectory(prefix="son_piper_chunks_") as tmp_dir:
                part_paths: list[Path] = []
                for idx, chunk in enumerate(chunks):
                    part = Path(tmp_dir) / f"part_{idx:04d}.wav"
                    self._run_piper_cli(exe, chunk, part)
                    part_paths.append(part)
                concat_audio_files(part_paths, out)

        final_path = repair_audio_extension(out) if repair_extension else out
        return TTSResult(
            audio_path=str(final_path),
            bytes_written=final_path.stat().st_size,
            provider=self.name,
            container=sniff_file_container(final_path) or "",
            chunks=len(chunks),
        )

    def _run_piper_cli(self, exe: str, text: str, out: Path) -> None:
        variables: dict[str, str] = {"exe": exe, "out": str(out)}
        if self.model_path:
            variables["model"] = self.model_path
            cmd = render_command_template("{exe} --model {model} --output_file {out}", variables)
        else:
            cmd = render_command_template("{exe} --output_file {out}", variables)
        run_command_provider(cmd, stdin_text=text, timeout=self.timeout)

    def _synthesize_with_python_voice(self, pv: Any, chunks: list[str], out: Path) -> None:
        import wave

        if len(chunks) == 1:
            with wave.open(str(out), "wb") as wf:
                pv.synthesize(" ".join(chunks), wf)
            return
        with tempfile.TemporaryDirectory(prefix="son_piper_py_") as tmp_dir:
            part_paths: list[Path] = []
            for idx, chunk in enumerate(chunks):
                part = Path(tmp_dir) / f"part_{idx:04d}.wav"
                with wave.open(str(part), "wb") as wf:
                    pv.synthesize(chunk, wf)
                part_paths.append(part)
            concat_audio_files(part_paths, out)


class CommandTTSProvider(TTSProvider):
    """User-declared shell template TTS provider with quote-safe rendering and lease hooks."""

    def __init__(
        self,
        command_template: str,
        *,
        name: str = "command",
        model: str = "",
        voice: str = "default",
        speed: float = 1.0,
        timeout: float = 120.0,
        warm_command: str = "",
        release_command: str = "",
        passthrough_env: Iterable[str] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.name = name
        self.command_template = command_template
        self.model = model
        self.voice = voice
        self.speed = speed
        self.timeout = float(timeout)
        self.warm_command = warm_command
        self.release_command = release_command
        self._env = filter_command_env(extra_env, passthrough_keys=passthrough_env)

    def warm(self) -> None:
        if not self.warm_command.strip():
            return
        cmd = render_command_template(
            self.warm_command,
            {"model": self.model, "voice": self.voice},
        )
        run_command_provider(cmd, timeout=self.timeout, env=self._env)

    def release(self) -> None:
        if not self.release_command.strip():
            return
        cmd = render_command_template(
            self.release_command,
            {"model": self.model, "voice": self.voice},
        )
        run_command_provider(cmd, timeout=self.timeout, env=self._env)

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        voice: str = "",
        normalize: bool = False,
        repair_extension: bool = False,
    ) -> TTSResult:
        spoken = prepare_spoken_text(text) if normalize else str(text)
        if not spoken.strip():
            raise SpeechError("Cannot synthesize empty TTS text")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        chosen_voice = voice or self.voice
        fmt = out.suffix.lstrip(".") or "wav"

        with tempfile.TemporaryDirectory(prefix="son_cmd_tts_") as tmp_dir:
            in_txt = Path(tmp_dir) / "input.txt"
            in_txt.write_text(spoken, encoding="utf-8")
            cmd = render_command_template(
                self.command_template,
                {
                    "input_path": str(in_txt),
                    "text_path": str(in_txt),
                    "output_path": str(out),
                    "format": fmt,
                    "voice": chosen_voice,
                    "model": self.model,
                    "speed": str(self.speed),
                },
            )
            run_command_provider(cmd, stdin_text=spoken, timeout=self.timeout, env=self._env)

        if not out.exists() or out.stat().st_size == 0:
            raise SpeechError(f"Command TTS provider produced no output file at {out}")

        final_path = repair_audio_extension(out) if repair_extension else out
        return TTSResult(
            audio_path=str(final_path),
            bytes_written=final_path.stat().st_size,
            provider=self.name,
            container=sniff_file_container(final_path) or "",
        )
