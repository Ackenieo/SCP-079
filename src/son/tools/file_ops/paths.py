"""Workspace path resolution, binary file detection, and per-session ReadTracker."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BINARY_EXTENSIONS = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff",
        ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
        ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".lib",
        ".db", ".sqlite", ".sqlite3", ".wal", ".shm",
        ".whl", ".egg", ".pyc", ".pyo", ".class",
        ".mp3", ".wav", ".ogg", ".flac", ".mp4", ".mov", ".avi", ".webm",
        ".woff", ".woff2", ".ttf", ".otf",
    }
)


def resolve_workspace_path(raw: str, ctx: dict[str, Any] | None = None) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute() and ctx and ctx.get("workspace_dir") is not None:
        p = Path(ctx["workspace_dir"]) / p
    return p.resolve()


def is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            sample = fh.read(4096)
        return b"\x00" in sample
    except OSError:
        return False


@dataclass(frozen=True)
class ReadRecord:
    mtime_ns: int
    sha256: str


class ReadTracker:
    """Tracks read files per session to warn/detect stale overwrites."""

    def __init__(self) -> None:
        self._records: dict[Path, ReadRecord] = {}

    def mark_read(self, path: Path, content: str) -> None:
        resolved = path.resolve()
        try:
            mtime = resolved.stat().st_mtime_ns
        except OSError:
            mtime = 0
        sha = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
        self._records[resolved] = ReadRecord(mtime_ns=mtime, sha256=sha)

    def was_read(self, path: Path) -> bool:
        return path.resolve() in self._records

    def is_stale(self, path: Path) -> bool:
        resolved = path.resolve()
        rec = self._records.get(resolved)
        if rec is None or not resolved.exists():
            return False
        try:
            stat = resolved.stat()
            if stat.st_mtime_ns == rec.mtime_ns:
                return False
            cur_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
            return cur_sha != rec.sha256
        except OSError:
            return False
