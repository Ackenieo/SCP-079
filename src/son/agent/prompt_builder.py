"""Session-start prompt assembly, workspace context loading, and tool-result hints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from son.config import RuntimeMode
from son.memory import DualZoneMemory
from son.skills import Skill, SkillStore

_MAX_SUBDIR_HINT_CHARS = 32_000


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _head_tail_truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max(1, (max_chars - 64) // 2)
    omitted = len(text) - half * 2
    return f"{text[:half]}\n\n...[truncated {omitted} chars]...\n\n{text[-half:]}"


def load_workspace_context_files(
    workspace_dir: str | Path | None,
    *,
    filenames: tuple[str, ...] = ("SOUL.md", "AGENTS.md"),
    max_chars: int = 16_000,
) -> str:
    """Load workspace-root context files while rejecting paths escaping workspace_dir."""
    if workspace_dir is None:
        return ""
    root = Path(workspace_dir).resolve()
    if not root.exists() or not root.is_dir():
        return ""
    sections: list[str] = []
    remaining = max_chars
    for name in filenames:
        candidate = root / name
        if not candidate.exists() or not candidate.is_file():
            continue
        if not _is_within(candidate, root):
            continue
        content = candidate.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            continue
        clipped = _head_tail_truncate(content, remaining)
        sections.append(f"[{name}]\n{clipped}")
        remaining -= len(clipped)
        if remaining <= 0:
            break
    return "\n\n".join(sections)


class PromptAssembler:
    """Assembles the session-start frozen system prompt (never mutated mid-session)."""

    def assemble(
        self,
        base_prompt: str,
        *,
        workspace_dir: str | Path | None = None,
        skills: SkillStore | None = None,
        memory: DualZoneMemory | None = None,
        memory_manager: Any | None = None,
        mode: RuntimeMode = "companion",
        platform: str = "cli",
    ) -> str:
        sections: list[str] = [base_prompt.strip()]
        ws_ctx = load_workspace_context_files(workspace_dir)
        if ws_ctx:
            sections.append(ws_ctx)
        if platform and mode == "companion":
            sections.append(f"[Runtime Surface: {platform}]")
        if skills is not None:
            idx = skills.index_block()
            if idx:
                sections.append(idx)
        if mode == "companion":
            snap = ""
            if memory_manager is not None:
                snap = str(memory_manager.system_prompt_block() or "")
            elif memory is not None:
                snap = memory.frozen_snapshot()
            if snap:
                sections.append(snap)
        return "\n\n".join(s for s in sections if s)


class SubdirectoryHintCollector:
    """Collects nested AGENTS.md/CONTEXT.md on file tool access and appends to tool results."""

    def __init__(self, filenames: tuple[str, ...] = ("AGENTS.md", "CONTEXT.md")) -> None:
        self.filenames = filenames
        self._seen_dirs: set[Path] = set()

    def collect_for_path(
        self,
        target_path: str | Path,
        workspace_dir: str | Path | None,
    ) -> str:
        if workspace_dir is None:
            return ""
        root = Path(workspace_dir).resolve()
        target = Path(target_path)
        if not target.is_absolute():
            target = root / target
        resolved_target = target.resolve()
        if not _is_within(resolved_target, root):
            return ""

        start_dir = resolved_target if resolved_target.is_dir() else resolved_target.parent
        chain: list[Path] = []
        cur = start_dir
        while _is_within(cur, root):
            if cur != root:
                chain.append(cur)
            if cur == root or cur.parent == cur:
                break
            cur = cur.parent

        collected: list[str] = []
        for directory in reversed(chain):
            if directory in self._seen_dirs:
                continue
            self._seen_dirs.add(directory)
            for fname in self.filenames:
                hint_file = directory / fname
                if hint_file.exists() and hint_file.is_file() and _is_within(hint_file, root):
                    body = hint_file.read_text(encoding="utf-8", errors="replace").strip()
                    if body:
                        rel = hint_file.resolve().relative_to(root)
                        collected.append(f"[Subdirectory Hint: {rel.as_posix()}]\n{body}")

        if not collected:
            return ""
        return _head_tail_truncate("\n\n".join(collected), _MAX_SUBDIR_HINT_CHARS)


def format_skill_command_message(skill: Skill, *, extra_input: str = "") -> str:
    """Render a /skill invocation as a user-role message to preserve system prompt caching."""
    parts = [f"[Skill Command: {skill.name}]", skill.content.strip()]
    if extra_input.strip():
        parts.append(f"[User Request]\n{extra_input.strip()}")
    return "\n\n".join(parts)
