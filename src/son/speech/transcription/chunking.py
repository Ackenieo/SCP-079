"""Per-provider upload limits and silence-aware audio splitting for long-form STT."""

from __future__ import annotations

import re
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from son.speech.base import STTResult, SpeechError
from son.speech.transcription.audio import (
    find_ffmpeg,
    probe_audio_duration,
    transcode_audio_for_stt,
)

_MB = 1024 * 1024
DEFAULT_MAX_UPLOAD_BYTES = 25 * _MB
_SEGMENT_HEADROOM = 0.9
_MAX_SILENCE_LOOKBACK_S = 60.0

_OPENAI_MODEL_MAX_SECONDS: dict[str, float] = {
    "gpt-4o-transcribe": 450.0,
    "gpt-4o-mini-transcribe": 450.0,
    "whisper-1": 600.0,
}

_SILENCE_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([\d.]+)")


def upload_limit(
    provider: str,
    model: str = "",
    *,
    max_bytes_override: int | None = None,
) -> tuple[int, float | None]:
    """Return ``(max_bytes, max_seconds_or_none)`` for one STT request."""
    max_bytes = (
        max_bytes_override
        if isinstance(max_bytes_override, int) and max_bytes_override > 0
        else DEFAULT_MAX_UPLOAD_BYTES
    )
    max_seconds: float | None = None
    if provider.strip().lower() in {"openai", "openai_compat"}:
        max_seconds = _OPENAI_MODEL_MAX_SECONDS.get(model.strip().lower())
    return max_bytes, max_seconds


def _fits_limit(path: Path, limit: tuple[int, float | None], duration: float | None) -> bool:
    max_bytes, max_seconds = limit
    if path.stat().st_size > max_bytes:
        return False
    return max_seconds is None or duration is None or duration <= max_seconds


def exceeds_upload_limit(
    path: str | Path,
    limit: tuple[int, float | None],
    *,
    duration_probe: Callable[[str | Path], float | None] = probe_audio_duration,
) -> bool:
    """Return True when *path* exceeds byte ceiling or measurable duration ceiling."""
    src = Path(path)
    if src.stat().st_size > limit[0]:
        return True
    if limit[1] is None:
        return False
    duration = duration_probe(src)
    return not _fits_limit(src, limit, duration)


def detect_silence_midpoints(
    path: str | Path,
    *,
    ffmpeg_bin: str | None = None,
    noise_db: str = "-35dB",
    min_silence_s: float = 0.4,
) -> list[float]:
    """Return sorted pause midpoints in seconds detected by ``ffmpeg silencedetect``."""
    exe = ffmpeg_bin if ffmpeg_bin is not None else find_ffmpeg()
    if not exe:
        return []
    cmd = [
        exe,
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-af",
        f"silencedetect=noise={noise_db}:d={min_silence_s}",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
    except Exception:
        return []
    stderr = proc.stderr or ""
    starts = [float(v) for v in _SILENCE_START_RE.findall(stderr)]
    ends = [float(v) for v in _SILENCE_END_RE.findall(stderr)]
    return sorted((max(0.0, s) + e) / 2.0 for s, e in zip(starts, ends) if e >= s)


def plan_cut_points(
    duration: float,
    target_segment_s: float,
    silences: Sequence[float],
    *,
    max_lookback_s: float = _MAX_SILENCE_LOOKBACK_S,
) -> list[float]:
    """Compute segment boundary timestamps preferring recent silences within lookback window."""
    if duration <= 0.0 or target_segment_s <= 0.0 or duration <= target_segment_s:
        return []
    cuts: list[float] = []
    pos = 0.0
    lookback = min(float(max_lookback_s), target_segment_s / 4.0)
    sorted_silences = sorted(float(s) for s in silences if 0.0 < s < duration)
    while duration - pos > target_segment_s:
        ideal = pos + target_segment_s
        min_cut = max(pos + 1.0, ideal - lookback)
        candidates = [s for s in sorted_silences if min_cut <= s <= ideal]
        cut = candidates[-1] if candidates else ideal
        if cut <= pos:
            cut = ideal
        cuts.append(round(cut, 3))
        pos = cut
    return cuts


def _default_ffmpeg_split(
    src: Path,
    cuts: Sequence[float],
    duration: float,
    out_dir: Path,
    ffmpeg_bin: str,
) -> list[Path]:
    boundaries = [0.0, *cuts, duration]
    parts: list[Path] = []
    suffix = src.suffix or ".m4a"
    for idx, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if end <= start:
            continue
        out_part = out_dir / f"seg_{idx:04d}{suffix}"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-to",
            f"{end:.3f}",
            "-i",
            str(src),
            "-c",
            "copy",
            str(out_part),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            raise SpeechError(f"ffmpeg segment split failed: {proc.stderr.strip()}")
        parts.append(out_part)
    return parts


def transcribe_oversized(
    path: str | Path,
    limit: tuple[int, float | None],
    dispatch_fn: Callable[[Path], STTResult],
    *,
    ffmpeg_bin: str | None = None,
    duration_probe: Callable[[str | Path], float | None] = probe_audio_duration,
    silence_finder: Callable[[str | Path], list[float]] | None = None,
    segment_splitter: Callable[[Path, Sequence[float], float, Path], list[Path]] | None = None,
    transcode_fn: Callable[[Path, Path], Path] | None = None,
) -> STTResult:
    """Compact-transcode and/or silence-split an oversized audio file and join ordered results."""
    src = Path(path)
    exe = ffmpeg_bin if ffmpeg_bin is not None else find_ffmpeg()

    with tempfile.TemporaryDirectory(prefix="son_stt_split_") as tmp_dir:
        work_dir = Path(tmp_dir)
        working = src

        # Try compact mono 16k AAC encode first if oversize and transcoding is available.
        if src.stat().st_size > limit[0]:
            compact_dst = work_dir / f"{src.stem}_compact.m4a"
            if transcode_fn is not None:
                working = transcode_fn(src, compact_dst)
            elif exe:
                working = transcode_audio_for_stt(src, compact_dst, target_format="m4a", ffmpeg_bin=exe)

        duration = duration_probe(working)
        if _fits_limit(working, limit, duration):
            return dispatch_fn(working)

        if duration is None or duration <= 0.0:
            size_mb = src.stat().st_size / _MB
            raise SpeechError(
                f"Audio file {src.name} ({size_mb:.1f} MB) exceeds limit {limit[0] / _MB:.1f} MB "
                "and duration could not be probed for segmentation"
            )

        max_bytes, max_seconds = limit
        target_by_bytes = duration * (max_bytes * _SEGMENT_HEADROOM) / max(1, working.stat().st_size)
        if max_seconds is not None:
            target_s = min(target_by_bytes, max_seconds * _SEGMENT_HEADROOM)
        else:
            target_s = target_by_bytes
        target_s = max(10.0, target_s)

        if silence_finder is not None:
            silences = silence_finder(working)
        elif exe:
            silences = detect_silence_midpoints(working, ffmpeg_bin=exe)
        else:
            silences = []

        cuts = plan_cut_points(duration, target_s, silences)
        if not cuts:
            return dispatch_fn(working)

        if segment_splitter is not None:
            segments = segment_splitter(working, cuts, duration, work_dir)
        elif exe:
            segments = _default_ffmpeg_split(working, cuts, duration, work_dir, exe)
        else:
            raise SpeechError(
                "ffmpeg is required to split oversized audio recordings into segments"
            )

        texts: list[str] = []
        provider_name = ""
        detected_lang = ""
        for seg in segments:
            res = dispatch_fn(seg)
            if not provider_name:
                provider_name = res.provider
            if not detected_lang and res.language:
                detected_lang = res.language
            cleaned = res.text.strip()
            if cleaned:
                texts.append(cleaned)

        joined = " ".join(texts).strip()
        return STTResult(
            text=joined,
            provider=provider_name or "chunked_stt",
            language=detected_lang,
            segments=tuple(texts),
        )
