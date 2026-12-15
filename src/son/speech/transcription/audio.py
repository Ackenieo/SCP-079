"""Audio file validation, duration probing, and ffmpeg preprocessing for STT."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from son.speech.base import AudioFormatError, SpeechError
from son.speech.container import CONTAINER_TO_EXT, sniff_file_container


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def validate_audio_file(
    path: str | Path,
    *,
    max_bytes: int | None = None,
) -> Path:
    """Validate that *path* exists, is a regular non-empty file, and fits *max_bytes*."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")
    if not src.is_file():
        raise AudioFormatError(f"Audio path is not a file: {src}")
    size = src.stat().st_size
    if size <= 0:
        raise AudioFormatError(f"Audio file is empty: {src}")
    if max_bytes is not None and max_bytes > 0 and size > max_bytes:
        raise AudioFormatError(
            f"Audio file size {size} bytes exceeds limit of {max_bytes} bytes: {src}"
        )
    return src


def probe_audio_duration(
    path: str | Path,
    *,
    ffprobe_bin: str | None = None,
) -> float | None:
    """Probe duration in seconds via ``ffprobe`` when available; returns ``None`` otherwise."""
    exe = ffprobe_bin if ffprobe_bin is not None else find_ffprobe()
    if not exe:
        return None
    cmd = [
        exe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    raw = (proc.stdout or "").strip()
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if val > 0.0 else None


def transcode_audio_for_stt(
    src: str | Path,
    dst: str | Path,
    *,
    target_format: str = "m4a",
    sample_rate: int = 16000,
    channels: int = 1,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Encode *src* to a compact mono 16 kHz STT-ready file (``m4a`` or ``wav``)."""
    exe = ffmpeg_bin if ffmpeg_bin is not None else find_ffmpeg()
    if not exe:
        raise SpeechError("ffmpeg is required for STT audio transcoding")
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    fmt = target_format.strip().lower().lstrip(".")
    cmd = [
        exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_p),
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
    ]
    if fmt == "wav":
        cmd.extend(["-c:a", "pcm_s16le"])
    else:
        cmd.extend(["-c:a", "aac", "-b:a", "32k", "-movflags", "+faststart"])
    cmd.append(str(dst_p))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise SpeechError(f"ffmpeg STT encode failed: {proc.stderr.strip()}")
    return dst_p


def prepare_audio_for_stt(
    src: str | Path,
    *,
    work_dir: str | Path | None = None,
    force_wav: bool = False,
    ffmpeg_bin: str | None = None,
) -> tuple[Path, bool]:
    """Prepare *src* for transcription; returns ``(prepared_path, is_temp)``.

    Converts Apple CoreAudio ``.caf`` containers automatically when ``ffmpeg`` exists, and
    returns a suffix-matched temp copy if the real magic container differs from extension.
    """
    src_p = validate_audio_file(src)
    container = sniff_file_container(src_p)
    exe = ffmpeg_bin if ffmpeg_bin is not None else find_ffmpeg()

    if force_wav and container != "wav":
        if exe:
            tmp_root = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="son_stt_wav_"))
            tmp_root.mkdir(parents=True, exist_ok=True)
            dst = tmp_root / f"{src_p.stem}.wav"
            transcode_audio_for_stt(src_p, dst, target_format="wav", ffmpeg_bin=exe)
            return dst, True

    if (container == "caf" or src_p.suffix.lower() == ".caf") and exe:
        tmp_root = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="son_stt_caf_"))
        tmp_root.mkdir(parents=True, exist_ok=True)
        dst = tmp_root / f"{src_p.stem}.wav"
        transcode_audio_for_stt(src_p, dst, target_format="wav", ffmpeg_bin=exe)
        return dst, True

    if container is not None:
        canonical_ext = CONTAINER_TO_EXT.get(container)
        if canonical_ext and src_p.suffix.lower() != canonical_ext.lower():
            tmp_root = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="son_stt_ext_"))
            tmp_root.mkdir(parents=True, exist_ok=True)
            dst = tmp_root / f"{src_p.stem}{canonical_ext}"
            dst.write_bytes(src_p.read_bytes())
            return dst, True

    return src_p, False
