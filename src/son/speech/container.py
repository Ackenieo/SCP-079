"""Magic-byte audio/AV container sniffing and extension repair (stdlib only)."""

from __future__ import annotations

from pathlib import Path

CONTAINER_TO_EXT: dict[str, str] = {
    "ogg": ".ogg",
    "wav": ".wav",
    "mp3": ".mp3",
    "aac": ".aac",
    "m4a": ".m4a",
    "mp4": ".mp4",
    "flac": ".flac",
    "webm": ".webm",
    "caf": ".caf",
}

CONTAINER_TO_MIME: dict[str, str] = {
    "ogg": "audio/ogg",
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "aac": "audio/aac",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
    "flac": "audio/flac",
    "webm": "audio/webm",
    "caf": "audio/x-caf",
}

_MP4_AUDIO_BRANDS = frozenset({b"m4a ", b"m4b "})
_PREFIX_CONTAINERS: tuple[tuple[bytes, str], ...] = (
    (b"OggS", "ogg"),
    (b"fLaC", "flac"),
    (b"ID3", "mp3"),
    (b"caff", "caf"),
)


def sniff_container(data: bytes) -> str | None:
    """Return canonical container id from magic bytes, or ``None`` if unrecognized."""
    if not data:
        return None
    if len(data) >= 8 and data[4:8] == b"ftyp":
        if len(data) >= 12 and data[8:12].lower() in _MP4_AUDIO_BRANDS:
            return "m4a"
        return "mp4"
    for prefix, container in _PREFIX_CONTAINERS:
        if data.startswith(prefix):
            return container
    if len(data) >= 12 and data[:4] == b"RIFF":
        # Only claim WAVE audio containers; RIFF/WEBP images return None.
        return "wav" if data[8:12] == b"WAVE" else None
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        # 0xFF 0xFx frame sync is shared by MPEG audio and ADTS AAC (layer bits == 00).
        return "aac" if (data[1] & 0xF6) == 0xF0 else "mp3"
    return None


def sniff_audio_ext(data: bytes, fallback_ext: str = ".ogg") -> str:
    """Return a canonical audio extension for *data*, falling back cleanly."""
    fallback = fallback_ext if fallback_ext.startswith(".") else f".{fallback_ext}"
    container = sniff_container(data)
    if container is None:
        return fallback
    if container == "mp4":
        return ".m4a"
    return CONTAINER_TO_EXT[container]


def sniff_file_container(path: str | Path) -> str | None:
    """Read the leading header of *path* and return its sniffed container id."""
    p = Path(path)
    if not p.is_file():
        return None
    with p.open("rb") as fh:
        header = fh.read(32)
    return sniff_container(header)


def repair_audio_extension(path: str | Path, *, expected_ext: str | None = None) -> Path:
    """Rename *path* when magic bytes reveal a different audio container extension."""
    src = Path(path)
    container = sniff_file_container(src)
    if container is None:
        return src
    target_ext = ".m4a" if container == "mp4" else CONTAINER_TO_EXT[container]
    if expected_ext:
        normalized_expected = expected_ext if expected_ext.startswith(".") else f".{expected_ext}"
        if normalized_expected.lower() != target_ext:
            expected_container = normalized_expected.lstrip(".").lower()
            if expected_container == container:
                target_ext = normalized_expected
    if src.suffix.lower() == target_ext.lower():
        return src
    dst = src.with_suffix(target_ext)
    if dst.exists():
        dst.unlink()
    src.replace(dst)
    return dst
