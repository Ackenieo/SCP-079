"""Line-numbered file reading and structured regex/glob search."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

from son.tools.file_ops.paths import is_binary_file, resolve_workspace_path

_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".pytest_cache", ".venv", "venv"})


def read_file_lines(
    raw_path: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    max_chars: int = 24_000,
    numbered: bool = True,
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = resolve_workspace_path(raw_path, ctx)
    if not path.exists() or not path.is_file():
        return {"success": False, "error": f"File not found: {path}"}
    if is_binary_file(path):
        return {"success": False, "error": f"Cannot read binary file as text: {path}"}

    text = path.read_text(encoding="utf-8", errors="replace")
    tracker = (ctx or {}).get("read_tracker")
    if tracker is not None:
        tracker.mark_read(path, text)

    lines = text.splitlines()
    total_lines = len(lines)
    s_idx = max(1, start_line) - 1
    e_idx = total_lines if end_line is None else min(total_lines, max(s_idx + 1, end_line))
    selected = lines[s_idx:e_idx]
    if numbered:
        rendered = "\n".join(f"{s_idx + i + 1}: {ln}" for i, ln in enumerate(selected))
    else:
        rendered = "\n".join(selected)
    truncated = len(rendered) > max_chars
    return {
        "success": True,
        "path": str(path),
        "total_lines": total_lines,
        "start_line": s_idx + 1,
        "end_line": e_idx,
        "content": rendered[:max_chars],
        "truncated": truncated,
    }


def search_files_structured(
    pattern: str,
    *,
    root: str = ".",
    regex: bool = False,
    glob: str = "*",
    context_lines: int = 0,
    limit: int = 50,
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root_path = resolve_workspace_path(root, ctx)
    if not root_path.exists():
        return {"success": False, "error": f"Search root not found: {root_path}"}

    compiled = re.compile(pattern) if regex else None
    matches: list[dict[str, Any]] = []

    files = [root_path] if root_path.is_file() else sorted(root_path.rglob("*"))
    for fpath in files:
        if any(part in _SKIP_DIRS for part in fpath.parts):
            continue
        if not fpath.is_file():
            continue
        if glob and glob != "*" and not fnmatch.fnmatch(fpath.name, glob):
            continue
        if is_binary_file(fpath):
            continue
        try:
            lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for idx, line in enumerate(lines):
            hit = bool(compiled.search(line)) if compiled is not None else (pattern in line)
            if not hit:
                continue
            entry: dict[str, Any] = {
                "path": str(fpath),
                "line": idx + 1,
                "text": line[:240],
            }
            if context_lines > 0:
                lo = max(0, idx - context_lines)
                hi = min(len(lines), idx + context_lines + 1)
                entry["context"] = [
                    f"{j + 1}: {lines[j][:200]}" for j in range(lo, hi)
                ]
            matches.append(entry)
            if len(matches) >= limit:
                return {"success": True, "matches": matches, "truncated": True}

    return {"success": True, "matches": matches, "truncated": False}
