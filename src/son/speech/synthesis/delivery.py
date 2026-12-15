"""Long-form TTS text splitting, PCM WAV wrapping, ffmpeg transcoding, and delivery profiles."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

from son.speech.base import SpeechError
from son.speech.container import sniff_file_container

FALLBACK_MAX_TEXT_LENGTH = 4000

PROVIDER_MAX_TEXT_LENGTH: dict[str, int] = {
    "openai_compat": 4096,
    "piper": 5000,
    "command": 4000,
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？；;])\s+|(?<=[。！？])\s*")


@dataclass(frozen=True)
class AudioDeliveryProfile:
    platform: str
    container: str
    codec: str
    max_bytes: int
    sample_rate: int = 24000
    channels: int = 1


DELIVERY_PROFILES: dict[str, AudioDeliveryProfile] = {
    "default": AudioDeliveryProfile("default", "mp3", "libmp3lame", 25 * 1024 * 1024, 24000, 1),
    "telegram": AudioDeliveryProfile("telegram", "ogg", "libopus", 20 * 1024 * 1024, 48000, 1),
    "discord": AudioDeliveryProfile("discord", "ogg", "libopus", 25 * 1024 * 1024, 48000, 1),
    "wechat": AudioDeliveryProfile("wechat", "mp3", "libmp3lame", 2 * 1024 * 1024, 24000, 1),
    "feishu": AudioDeliveryProfile("feishu", "ogg", "libopus", 10 * 1024 * 1024, 48000, 1),
}


def resolve_max_text_length(provider: str | None, override: int | None = None) -> int:
    """Resolve input-character cap for *provider* with optional positive override."""
    if isinstance(override, int) and not isinstance(override, bool) and override > 0:
        return override
    key = (provider or "").strip().lower()
    return PROVIDER_MAX_TEXT_LENGTH.get(key, FALLBACK_MAX_TEXT_LENGTH)


def get_delivery_profile(platform: str | None = None) -> AudioDeliveryProfile:
    key = (platform or "default").strip().lower()
    return DELIVERY_PROFILES.get(key, DELIVERY_PROFILES["default"])


def _hard_slice(text: str, max_chars: int) -> list[str]:
    return [text[i : i + max_chars].strip() for i in range(0, len(text), max_chars) if text[i : i + max_chars].strip()]


def _split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]
    words = sentence.split(" ")
    if len(words) == 1:
        return _hard_slice(sentence, max_chars)
    chunks: list[str] = []
    cur = ""
    for word in words:
        if len(word) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(_hard_slice(word, max_chars))
            continue
        candidate = f"{cur} {word}".strip() if cur else word
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                chunks.append(cur)
            cur = word
    if cur:
        chunks.append(cur)
    return chunks


def split_text_for_tts(text: str, max_chars: int = 4096) -> list[str]:
    """Split *text* along paragraph and sentence boundaries without exceeding *max_chars*."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    limit = max(1, int(max_chars))
    if len(cleaned) <= limit:
        return [cleaned]

    chunks: list[str] = []
    current = ""
    for para in re.split(r"\n{2,}", cleaned):
        p = para.strip()
        if not p:
            continue
        for raw_sent in _SENTENCE_SPLIT_RE.split(p):
            sent = raw_sent.strip()
            if not sent:
                continue
            for piece in _split_oversized_sentence(sent, limit):
                joiner = " " if current else ""
                if len(current) + len(joiner) + len(piece) <= limit:
                    current = f"{current}{joiner}{piece}"
                else:
                    if current:
                        chunks.append(current)
                    current = piece
    if current:
        chunks.append(current)
    return chunks


def wrap_pcm_as_wav(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM frames in a canonical RIFF/WAVE container in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _concat_wav_files_pure_python(paths: list[Path], dst: Path) -> Path:
    with wave.open(str(paths[0]), "rb") as first:
        params = first.getparams()
        frames = [first.readframes(first.getnframes())]
    for p in paths[1:]:
        with wave.open(str(p), "rb") as nxt:
            if (nxt.getnchannels(), nxt.getsampwidth(), nxt.getframerate()) != (
                params.nchannels,
                params.sampwidth,
                params.framerate,
            ):
                raise SpeechError("Cannot concatenate WAV chunks with mismatched audio parameters")
            frames.append(nxt.readframes(nxt.getnframes()))
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as out:
        out.setparams(params)
        for chunk in frames:
            out.writeframes(chunk)
    return dst


def transcode_audio(
    src: str | Path,
    dst: str | Path,
    *,
    codec: str | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Transcode *src* to *dst* using ``ffmpeg``."""
    exe = ffmpeg_bin or find_ffmpeg()
    if not exe:
        raise SpeechError("ffmpeg is required for audio transcoding")
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_p)]
    if codec:
        cmd.extend(["-c:a", codec])
    if sample_rate:
        cmd.extend(["-ar", str(sample_rate)])
    if channels:
        cmd.extend(["-ac", str(channels)])
    cmd.append(str(dst_p))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SpeechError(f"ffmpeg transcode failed: {proc.stderr.strip()}")
    return dst_p


def concat_audio_files(
    paths: list[Path],
    dst: str | Path,
    *,
    profile: AudioDeliveryProfile | None = None,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Combine synthesized audio *paths* into *dst*, transcoding if *profile* requests it."""
    if not paths:
        raise SpeechError("No audio chunks provided for concatenation")
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    exe = ffmpeg_bin if ffmpeg_bin is not None else find_ffmpeg()

    if len(paths) == 1 and profile is None:
        if paths[0].resolve() != dst_p.resolve():
            shutil.copyfile(paths[0], dst_p)
        return dst_p

    if (
        profile is None
        and all(p.suffix.lower() == ".wav" or sniff_file_container(p) == "wav" for p in paths)
        and dst_p.suffix.lower() == ".wav"
    ):
        try:
            return _concat_wav_files_pure_python(paths, dst_p)
        except SpeechError:
            if not exe:
                raise

    if not exe:
        # Raw byte join fallback when ffmpeg is absent (valid for uniform MP3 frames/tests)
        with dst_p.open("wb") as out:
            for p in paths:
                out.write(p.read_bytes())
        return dst_p

    with tempfile.TemporaryDirectory(prefix="son_tts_concat_") as tmp_dir:
        list_file = Path(tmp_dir) / "inputs.txt"
        lines = [
            f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for p in paths
        ]
        list_file.write_text("\n".join(lines), encoding="utf-8")
        cmd = [
            exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
        ]
        if profile is not None:
            cmd.extend(["-c:a", profile.codec, "-ar", str(profile.sample_rate), "-ac", str(profile.channels)])
        else:
            cmd.extend(["-c", "copy"])
        cmd.append(str(dst_p))
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise SpeechError(f"ffmpeg concat failed: {proc.stderr.strip()}")
    return dst_p
