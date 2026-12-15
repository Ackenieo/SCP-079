"""Profile-scoped and ephemeral directory resolution using ContextVar."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator

_SON_HOME_VAR: ContextVar[Path | None] = ContextVar("son_home_var", default=None)
_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_segment(value: str, fallback: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip()).strip("._-")
    return cleaned or fallback


def get_son_home() -> Path:
    """Resolve active state root: ContextVar > SON_HOME env > ~/.son."""
    scoped = _SON_HOME_VAR.get()
    if scoped is not None:
        return scoped
    env_home = os.environ.get("SON_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".son").resolve()


def set_son_home(path: str | Path | None) -> Path | None:
    """Set the active home directory in the current context."""
    resolved = Path(path).expanduser().resolve() if path is not None else None
    _SON_HOME_VAR.set(resolved)
    return resolved


@contextmanager
def scoped_home(path: str | Path, *, create: bool = True) -> Iterator[Path]:
    """Temporarily bind ``get_son_home()`` to *path* within the active context."""
    resolved = Path(path).expanduser().resolve()
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    token = _SON_HOME_VAR.set(resolved)
    try:
        yield resolved
    finally:
        _SON_HOME_VAR.reset(token)


@contextmanager
def ephemeral_case_home(
    run_id: str,
    case_id: str,
    *,
    base_dir: str | Path | None = None,
    cleanup: bool = True,
) -> Iterator[Path]:
    """Create an isolated temporary SON_HOME for a single ``data_synth`` case."""
    root = (
        Path(base_dir).expanduser().resolve()
        if base_dir is not None
        else Path(tempfile.gettempdir()) / "son_synth"
    )
    safe_run = _sanitize_segment(run_id, "run")
    safe_case = _sanitize_segment(case_id, "case")
    case_dir = root / safe_run / safe_case
    case_dir.mkdir(parents=True, exist_ok=True)
    with scoped_home(case_dir, create=True) as active:
        try:
            yield active
        finally:
            if cleanup:
                shutil.rmtree(case_dir, ignore_errors=True)


def state_db_path(home: Path | None = None) -> Path:
    base = home or get_son_home()
    return base / "state.db"


def memories_dir(home: Path | None = None) -> Path:
    base = home or get_son_home()
    return base / "memories"


def skills_dir(home: Path | None = None) -> Path:
    base = home or get_son_home()
    return base / "skills"


def approvals_path(home: Path | None = None) -> Path:
    base = home or get_son_home()
    return base / "approvals" / "queue.json"


def cron_store_path(home: Path | None = None) -> Path:
    base = home or get_son_home()
    return base / "cron" / "jobs.json"


def cache_dir(home: Path | None = None) -> Path:
    base = home or get_son_home()
    return base / "cache"
