"""Prompt-cache prefix piece digesting, divergence detection, and hit-rate tracking."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

Pieces = tuple[tuple[str, bytes], ...]


def _is_cache_marker(key: str, value: Any) -> bool:
    return isinstance(value, dict) and (
        (key == "cache_control" and value.get("type") == "ephemeral")
        or (key == "cachePoint" and "type" in value)
    )


def _normalize_rendered(value: Any) -> Any:
    if isinstance(value, dict):
        rendered = {
            k: _normalize_rendered(v)
            for k, v in value.items()
            if not _is_cache_marker(k, v)
        }
        content = rendered.get("content")
        if isinstance(content, list) and len(content) == 1:
            part = content[0]
            if isinstance(part, dict) and set(part.keys()) == {"type", "text"} and part["type"] == "text":
                rendered["content"] = part["text"]
        return rendered
    if isinstance(value, list):
        return [
            _normalize_rendered(item)
            for item in value
            if not (
                isinstance(item, dict)
                and item
                and all(_is_cache_marker(k, v) for k, v in item.items())
            )
        ]
    return value


def _digest_piece(value: Any) -> bytes:
    encoded = json.dumps(
        _normalize_rendered(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=str,
    )
    return hashlib.blake2b(encoded.encode("utf-8", errors="surrogatepass"), digest_size=16).digest()


def _message_kind(msg: dict[str, Any]) -> str:
    role = str(msg.get("role") or "other")
    if role == "developer":
        return "system"
    if role in ("system", "user", "assistant", "tool"):
        return role
    return "other"


def request_pieces(
    *,
    model: str,
    tools: list[dict[str, Any]] | None,
    messages: list[dict[str, Any]],
) -> Pieces:
    """Cut a request into ordered prefix-cache pieces (kind, 16-byte blake2b digest)."""
    pieces: list[tuple[str, bytes]] = [("model", _digest_piece(model))]
    if tools:
        pieces.append(("tools", _digest_piece(tools)))
    for msg in messages:
        pieces.append((_message_kind(msg), _digest_piece(msg)))
    return tuple(pieces)


def diverged_at(previous: Pieces | None, current: Pieces) -> str:
    """Return 'none' while extending previous, 'truncated' if shorter, 'unknown' if first, or piece kind."""
    if not previous:
        return "unknown"
    for idx, prev_piece in enumerate(previous):
        if idx >= len(current):
            return "truncated"
        if current[idx] != prev_piece:
            return prev_piece[0]
    return "none"


@dataclass
class PromptCacheTracker:
    """Tracks prefix cache extensions, divergence reasons, and cached token economics."""

    previous_pieces: Pieces | None = None
    divergences: list[str] = field(default_factory=list)
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0

    def observe_request(
        self,
        *,
        model: str,
        tools: list[dict[str, Any]] | None,
        messages: list[dict[str, Any]],
    ) -> str:
        cur = request_pieces(model=model, tools=tools, messages=messages)
        verdict = diverged_at(self.previous_pieces, cur)
        self.total_requests += 1
        if verdict not in ("none", "unknown"):
            self.divergences.append(verdict)
        self.previous_pieces = cur
        return verdict

    def record_usage(self, *, prompt_tokens: int, cached_tokens: int = 0) -> None:
        self.total_prompt_tokens += max(0, prompt_tokens)
        self.total_cached_tokens += max(0, min(prompt_tokens, cached_tokens))

    @property
    def divergence_count(self) -> int:
        return len(self.divergences)

    @property
    def hit_rate(self) -> float:
        if self.total_prompt_tokens <= 0:
            return 0.0
        return self.total_cached_tokens / self.total_prompt_tokens
