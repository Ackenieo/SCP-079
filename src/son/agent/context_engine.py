"""Two-stage context engine: transcript repair, zero-LLM pruning, and boundary-aware compaction."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from son.paths import get_son_home


def estimate_tokens(value: Any) -> int:
    """Fast heuristic token estimator (~3.2 chars/token + per-message framing)."""
    if isinstance(value, str):
        return max(1, len(value) // 3) if value else 0
    if isinstance(value, list):
        total = 0
        for item in value:
            if isinstance(item, dict):
                total += 4 + estimate_tokens(str(item.get("content") or ""))
                if item.get("tool_calls"):
                    total += estimate_tokens(json.dumps(item["tool_calls"], ensure_ascii=False))
            else:
                total += estimate_tokens(str(item))
        return total
    return max(1, len(str(value)) // 3)


@dataclass(frozen=True)
class ContextBreakdown:
    system_tokens: int
    tools_tokens: int
    user_tokens: int
    assistant_tokens: int
    tool_result_tokens: int
    total_tokens: int
    context_window: int
    utilization_ratio: float


def compute_context_breakdown(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    context_window: int = 128_000,
) -> ContextBreakdown:
    sys_t = user_t = asst_t = tool_t = 0
    for msg in messages:
        role = msg.get("role")
        tok = 4 + estimate_tokens(str(msg.get("content") or ""))
        if msg.get("tool_calls"):
            tok += estimate_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
        if role == "system":
            sys_t += tok
        elif role == "user":
            user_t += tok
        elif role == "assistant":
            asst_t += tok
        elif role == "tool":
            tool_t += tok
    tools_t = estimate_tokens(json.dumps(tools, ensure_ascii=False)) if tools else 0
    total = sys_t + tools_t + user_t + asst_t + tool_t
    ratio = (total / context_window) if context_window > 0 else 0.0
    return ContextBreakdown(
        system_tokens=sys_t,
        tools_tokens=tools_t,
        user_tokens=user_t,
        assistant_tokens=asst_t,
        tool_result_tokens=tool_t,
        total_tokens=total,
        context_window=context_window,
        utilization_ratio=round(ratio, 4),
    )


def repair_transcript(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure valid OpenAI tool-call pairing, JSON args, and strict role alternation."""
    repaired: list[dict[str, Any]] = []
    pending_call_ids: list[str] = []
    pending_call_names: dict[str, str] = {}

    def _flush_dangling() -> None:
        nonlocal pending_call_ids, pending_call_names
        for cid in pending_call_ids:
            repaired.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": pending_call_names.get(cid, "unknown"),
                    "content": json.dumps(
                        {"success": False, "error": "Synthetic repair: missing tool result"}
                    ),
                }
            )
        pending_call_ids = []
        pending_call_names = {}

    for raw in messages:
        msg = dict(raw)
        role = msg.get("role")

        if role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            if cid and cid in pending_call_ids:
                pending_call_ids.remove(cid)
                repaired.append(msg)
            # Drop orphaned tool messages whose call_id has no preceding assistant tool_call
            continue

        if pending_call_ids:
            _flush_dangling()

        if role == "assistant" and msg.get("tool_calls"):
            normalized_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_copy = dict(tc)
                cid = str(tc_copy.get("id") or f"call_repaired_{idx}")
                tc_copy["id"] = cid
                fn = dict(tc_copy.get("function") or {})
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    fn["arguments"] = json.dumps(raw_args, ensure_ascii=False)
                elif isinstance(raw_args, str):
                    try:
                        json.loads(raw_args)
                    except json.JSONDecodeError:
                        fn["arguments"] = json.dumps({"_raw": raw_args}, ensure_ascii=False)
                else:
                    fn["arguments"] = "{}"
                tc_copy["function"] = fn
                normalized_calls.append(tc_copy)
                pending_call_ids.append(cid)
                pending_call_names[cid] = str(fn.get("name") or "unknown")
            msg["tool_calls"] = normalized_calls
            repaired.append(msg)
            continue

        if role == "user" and repaired and repaired[-1].get("role") == "user":
            prev = dict(repaired[-1])
            prev["content"] = f"{prev.get('content', '')}\n\n{msg.get('content', '')}".strip()
            if msg.get("_pinned"):
                prev["_pinned"] = True
            repaired[-1] = prev
            continue

        repaired.append(msg)

    if pending_call_ids:
        _flush_dangling()

    return repaired


def prune_old_tool_results(
    messages: list[dict[str, Any]],
    *,
    keep_recent_messages: int = 6,
    max_result_chars: int = 500,
) -> tuple[list[dict[str, Any]], int]:
    """Stage 1 zero-LLM pruning: stub oversized older tool outputs while keeping pinned & recent."""
    if len(messages) <= keep_recent_messages + 1:
        return [dict(m) for m in messages], 0

    cutoff = len(messages) - keep_recent_messages
    chars_saved = 0
    pruned: list[dict[str, Any]] = []

    for idx, raw in enumerate(messages):
        msg = dict(raw)
        if (
            idx > 0
            and idx < cutoff
            and msg.get("role") == "tool"
            and not msg.get("_pinned")
        ):
            content = str(msg.get("content") or "")
            if len(content) > max_result_chars:
                head = content[: max(60, max_result_chars // 2)]
                tail = content[-max(60, max_result_chars // 3) :]
                stub = f"{head}\n...[pruned {len(content) - len(head) - len(tail)} chars]...\n{tail}"
                chars_saved += len(content) - len(stub)
                msg["content"] = stub
        pruned.append(msg)
    return pruned, chars_saved


class ContextCompressor:
    """Stage 2 boundary-aware structured compression with archive & deterministic fallback."""

    def __init__(
        self,
        *,
        context_window: int = 128_000,
        compaction_ratio: float = 0.65,
        keep_recent_messages: int = 8,
        archive_dir: Path | None = None,
    ) -> None:
        self.context_window = context_window
        self.compaction_ratio = compaction_ratio
        self.keep_recent_messages = keep_recent_messages
        self.archive_dir = archive_dir
        self.compaction_count = 0

    def should_compact(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        threshold_messages: int = 40,
    ) -> bool:
        if len(messages) > threshold_messages:
            return True
        bd = compute_context_breakdown(messages, tools, context_window=self.context_window)
        return bd.utilization_ratio >= self.compaction_ratio

    def _archive_transcript(self, messages: list[dict[str, Any]], session_id: str) -> str | None:
        base = self.archive_dir if self.archive_dir is not None else (get_son_home() / "archives")
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = base / f"compact_{session_id[:12]}_{stamp}_{uuid.uuid4().hex[:6]}.json"
        dest.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(dest)

    @staticmethod
    def _deterministic_summary(dropped: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for m in dropped:
            role = m.get("role", "msg")
            content = str(m.get("content") or "").strip().replace("\n", " ")
            if m.get("tool_calls"):
                names = [str((tc.get("function") or {}).get("name", "")) for tc in m["tool_calls"]]
                lines.append(f"- assistant called tools: {', '.join(names)}")
            if content:
                lines.append(f"- {role}: {content[:160]}")
        return "[Compacted Earlier Context]\n" + "\n".join(lines[-20:])

    def compress(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "session",
        aux_client: Any = None,
        keep_recent: int | None = None,
        on_pre_compress: Any = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        keep_n = keep_recent if keep_recent is not None else self.keep_recent_messages
        if len(messages) <= keep_n + 2:
            return messages, False

        # Stage 1 prune first before full structural compaction
        working, _ = prune_old_tool_results(messages, keep_recent_messages=keep_n)
        has_system = bool(working and working[0].get("role") == "system")
        start_idx = 1 if has_system else 0

        split_idx = len(working) - keep_n
        # Protect assistant(tool_calls) -> tool boundaries
        while split_idx > start_idx and working[split_idx].get("role") == "tool":
            split_idx -= 1
        if split_idx <= start_idx:
            return working, False

        pinned_middle: list[dict[str, Any]] = []
        droppable: list[dict[str, Any]] = []
        for m in working[start_idx:split_idx]:
            if m.get("_pinned"):
                pinned_middle.append(dict(m))
            else:
                droppable.append(m)

        if not droppable:
            return working, False

        if on_pre_compress is not None:
            on_pre_compress(droppable, session_id=session_id)

        self._archive_transcript(working, session_id)

        summary_text = ""
        if aux_client is not None:
            try:
                summary_prompt = [
                    {
                        "role": "system",
                        "content": "Summarize the prior conversation concisely preserving clinical facts, tool findings, and open questions.",
                    },
                    {
                        "role": "user",
                        "content": json.dumps(droppable, ensure_ascii=False)[:16000],
                    },
                ]
                res = aux_client.complete("compression", summary_prompt)
                if isinstance(res, str) and res.strip():
                    summary_text = f"[Compacted Earlier Context]\n{res.strip()}"
            except Exception:
                summary_text = ""

        if not summary_text:
            summary_text = self._deterministic_summary(droppable)

        summary_msg = {"role": "assistant", "content": summary_text, "_compressed_summary": True}
        prefix = [working[0]] if has_system else []
        tail = working[split_idx:]

        rebuilt = prefix + pinned_middle
        if tail and tail[0].get("role") == "user":
            rebuilt.extend([summary_msg, *tail])
        else:
            rebuilt.append({"role": "user", "content": summary_text, "_compressed_summary": True})
            rebuilt.extend(tail)

        self.compaction_count += 1
        return repair_transcript(rebuilt), True
