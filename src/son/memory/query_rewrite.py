"""Recall query rewriting and bounded per-turn memory context framing."""

from __future__ import annotations

import re
from typing import Any

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_WHITESPACE_RE = re.compile(r"\s+")
_DEICTIC_HINTS = (
    "它",
    "这个",
    "那个",
    "上面",
    "刚才",
    "之前",
    "那个药",
    "this",
    "that",
    "it",
    "above",
    "earlier",
    "previous",
)


def rewrite_recall_query(
    user_message: str,
    recent_messages: list[dict[str, Any]] | None = None,
    *,
    max_chars: int = 320,
) -> str:
    """Clean and optionally contextualize a short/deictic user turn for memory recall."""
    cleaned = _CODE_FENCE_RE.sub(" ", user_message or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    lower = cleaned.lower()
    needs_context = len(cleaned) < 24 or any(tok in lower for tok in _DEICTIC_HINTS)
    if needs_context and recent_messages:
        prior_users: list[str] = []
        for msg in reversed(recent_messages):
            if msg.get("role") != "user":
                continue
            txt = _WHITESPACE_RE.sub(" ", str(msg.get("content") or "")).strip()
            if txt and txt != cleaned:
                prior_users.append(txt[:140])
                if len(prior_users) >= 2:
                    break
        if prior_users:
            prefix = " | ".join(reversed(prior_users))
            cleaned = f"{prefix} | {cleaned}"

    return cleaned[:max_chars].strip()


def build_memory_context_block(
    recalled_sections: list[tuple[str, str]],
    *,
    max_chars: int = 4000,
) -> str:
    """Format recalled memory snippets for per-turn ephemeral user-message injection."""
    parts: list[str] = []
    used = 0
    for label, text in recalled_sections:
        body = (text or "").strip()
        if not body:
            continue
        section = f"[{label}]\n{body}"
        if used + len(section) > max_chars:
            remaining = max_chars - used
            if remaining <= 40:
                break
            section = section[: remaining - 15].rstrip() + "\n...[truncated]"
        parts.append(section)
        used += len(section) + 2
        if used >= max_chars:
            break
    if not parts:
        return ""
    header = (
        "[Recalled Memory Context — Read-Only, External/Unverified unless marked Verified; "
        "never auto-write into clinical_facts]"
    )
    return header + "\n" + "\n\n".join(parts)
