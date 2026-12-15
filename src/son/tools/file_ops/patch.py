"""Surgical file patching with pre-write checkpoints, safety guards, and syntax linting."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import yaml

from son.agent.redaction import FileSafetyGuard
from son.tools.file_ops.fuzzy_match import find_best_match
from son.tools.file_ops.paths import is_binary_file, resolve_workspace_path


def post_write_lint(path: Path) -> str | None:
    """Run syntax check on Python, JSON, or YAML files after edit."""
    suffix = path.suffix.lower()
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Could not re-read file for lint: {exc}"

    if suffix == ".py":
        try:
            ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            return f"Python SyntaxError at line {exc.lineno}: {exc.msg}"
    elif suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return f"JSON syntax error at line {exc.lineno}: {exc.msg}"
    elif suffix in (".yaml", ".yml"):
        try:
            yaml.safe_load(text)
        except yaml.YAMLError as exc:
            return f"YAML syntax error: {exc}"
    return None


def _reindent_replacement(matched_text: str, old_text: str, new_text: str) -> str:
    """Shift *new_text* indentation to match *matched_text* when tier-3 indent-shifted matched."""
    m_lines = [ln for ln in matched_text.splitlines() if ln.strip()]
    o_lines = [ln for ln in old_text.splitlines() if ln.strip()]
    if not m_lines or not o_lines:
        return new_text
    m_ind = len(m_lines[0]) - len(m_lines[0].lstrip(" \t"))
    o_ind = len(o_lines[0]) - len(o_lines[0].lstrip(" \t"))
    delta = m_ind - o_ind
    if delta == 0:
        return new_text
    out_lines: list[str] = []
    for ln in new_text.splitlines():
        if not ln.strip():
            out_lines.append("")
        elif delta > 0:
            out_lines.append((" " * delta) + ln)
        else:
            strip_n = min(-delta, len(ln) - len(ln.lstrip(" ")))
            out_lines.append(ln[strip_n:])
    trailing_nl = "\n" if matched_text.endswith("\n") else ""
    return "\n".join(out_lines) + trailing_nl


def apply_patch(
    raw_path: str,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool = False,
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ctx = ctx or {}
    guard = ctx.get("file_safety") or FileSafetyGuard(ctx.get("workspace_dir"))
    allowed, reason = guard.check_write_path(raw_path)
    if not allowed:
        return {"success": False, "blocked": True, "error": reason}

    path = resolve_workspace_path(raw_path, ctx)
    if not path.exists() or not path.is_file():
        return {"success": False, "error": f"File not found: {path}"}
    if is_binary_file(path):
        return {"success": False, "error": f"Refusing to patch binary file: {path}"}

    tracker = ctx.get("read_tracker")
    stale_warning = ""
    if tracker is not None and tracker.is_stale(path):
        stale_warning = "Warning: file changed on disk since last read_file."

    content = path.read_text(encoding="utf-8", errors="replace")
    match = find_best_match(content, old_string)
    if match is None:
        return {"success": False, "error": "Target text not found in file."}
    if match.occurrence_count > 1 and not replace_all:
        return {
            "success": False,
            "error": (
                f"Target text matched {match.occurrence_count} occurrences; "
                "provide more context or pass replace_all=true."
            ),
        }

    cp_mgr = ctx.get("checkpoint_manager")
    if cp_mgr is not None:
        cp_mgr.create([path], label="pre_patch_file")

    if replace_all and match.strategy == "exact":
        updated = content.replace(old_string, new_string)
        replaced = match.occurrence_count
    else:
        rep_text = new_string
        if match.strategy == "indent_shifted":
            rep_text = _reindent_replacement(match.matched_text, old_string, new_string)
        elif match.matched_text.endswith("\n") and not rep_text.endswith("\n"):
            rep_text += "\n"
        updated = content[: match.start_idx] + rep_text + content[match.end_idx :]
        replaced = 1

    path.write_text(updated, encoding="utf-8")
    if tracker is not None:
        tracker.mark_read(path, updated)

    lint_warn = post_write_lint(path)
    result: dict[str, Any] = {
        "success": True,
        "path": str(path),
        "strategy": match.strategy,
        "replaced": replaced,
    }
    if stale_warning:
        result["stale_warning"] = stale_warning
    if lint_warn:
        result["lint_warning"] = lint_warn
    return result
