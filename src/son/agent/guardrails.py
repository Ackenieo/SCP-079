"""Tool-loop guardrails (cycle detection, stubbing, loop caps), repetition, and empty-response guards."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Literal

FAILURE_TOLERANT_TOOLS = frozenset({"shell_exec", "browser_action", "web_search"})
PROGRESS_RESET_TOOLS = frozenset(
    {"write_file", "shell_exec", "memory_manage", "skill_manage", "cron_manage"}
)
IDENTICAL_STUB_MIN_CHARS = 512
_MAX_CYCLE_PERIOD = 4


@dataclass(frozen=True)
class LoopCapConfig:
    max_web_searches: int = 50
    max_subagents: int = 50


@dataclass(frozen=True)
class GuardrailDecision:
    action: Literal["allow", "warn", "steer", "halt"] = "allow"
    message: str = ""
    stub_result: str | None = None


def _hash_payload(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


class ToolLoopGuardrail:
    """Tracks per-turn tool calls for failures, repeating cycles, duplicate blobs, and caps."""

    def __init__(
        self,
        *,
        loop_caps: LoopCapConfig | None = None,
        exact_failure_warn_after: int = 2,
        exact_failure_block_after: int = 3,
        same_tool_failure_warn_after: int = 3,
        same_tool_failure_halt_after: int = 5,
        no_progress_warn_after: int = 3,
        no_progress_block_after: int = 5,
    ) -> None:
        self.loop_caps = loop_caps or LoopCapConfig()
        self.exact_failure_warn_after = exact_failure_warn_after
        self.exact_failure_block_after = exact_failure_block_after
        self.same_tool_failure_warn_after = same_tool_failure_warn_after
        self.same_tool_failure_halt_after = same_tool_failure_halt_after
        self.no_progress_warn_after = no_progress_warn_after
        self.no_progress_block_after = no_progress_block_after
        self.reset_for_turn()

    def reset_for_turn(self) -> None:
        self._exact_failures: dict[tuple[str, str], int] = defaultdict(int)
        self._same_tool_failures: dict[str, int] = defaultdict(int)
        self._history: deque[tuple[str, str, str]] = deque(maxlen=64)
        self._seen_large_results: set[tuple[str, str, str]] = set()
        self._web_search_count = 0
        self._subagent_count = 0

    def before_call(self, tool_name: str, args: dict[str, Any]) -> GuardrailDecision:
        if tool_name == "web_search" and self.loop_caps.max_web_searches > 0:
            if self._web_search_count >= self.loop_caps.max_web_searches:
                return GuardrailDecision(
                    action="halt",
                    message=f"Per-turn web_search cap exceeded ({self.loop_caps.max_web_searches}).",
                )
            self._web_search_count += 1

        if tool_name == "delegate_task" and self.loop_caps.max_subagents > 0:
            if self._subagent_count >= self.loop_caps.max_subagents:
                return GuardrailDecision(
                    action="halt",
                    message=f"Per-turn delegate_task cap exceeded ({self.loop_caps.max_subagents}).",
                )
            self._subagent_count += 1

        args_h = _hash_payload(args)
        exact_n = self._exact_failures.get((tool_name, args_h), 0)
        if exact_n >= self.exact_failure_block_after:
            return GuardrailDecision(
                action="halt",
                message=f"Halted: {tool_name} failed {exact_n} times with identical arguments.",
            )
        if exact_n >= self.exact_failure_warn_after:
            return GuardrailDecision(
                action="warn",
                message=f"Warning: {tool_name} has already failed {exact_n} times with the same arguments.",
            )

        if tool_name not in FAILURE_TOLERANT_TOOLS:
            same_n = self._same_tool_failures.get(tool_name, 0)
            if same_n >= self.same_tool_failure_halt_after:
                return GuardrailDecision(
                    action="halt",
                    message=f"Halted: {tool_name} failed {same_n} consecutive times.",
                )
            if same_n >= self.same_tool_failure_warn_after:
                return GuardrailDecision(
                    action="warn",
                    message=f"Warning: {tool_name} has failed {same_n} times this turn.",
                )
        return GuardrailDecision(action="allow")

    def _detect_cycle_laps(self) -> tuple[int, int]:
        """Return (period, laps) for trailing identical (tool, args, result) streak or cycle."""
        items = list(self._history)
        n = len(items)
        if n == 0:
            return 0, 0
        best_period, best_laps = 0, 0
        for period in range(1, _MAX_CYCLE_PERIOD + 1):
            if n < period * 2:
                continue
            unit = items[-period:]
            laps = 1
            pos = n - period * 2
            while pos >= 0 and items[pos : pos + period] == unit:
                laps += 1
                pos -= period
            if laps > best_laps:
                best_period, best_laps = period, laps
        return best_period, best_laps

    def record_outcome(
        self,
        tool_name: str,
        args: dict[str, Any],
        result_str: str,
        *,
        is_error: bool = False,
    ) -> GuardrailDecision:
        args_h = _hash_payload(args)
        res_h = hashlib.sha256(result_str.encode("utf-8", errors="replace")).hexdigest()[:16]

        if is_error:
            self._exact_failures[(tool_name, args_h)] += 1
            if tool_name not in FAILURE_TOLERANT_TOOLS:
                self._same_tool_failures[tool_name] += 1
        elif tool_name in PROGRESS_RESET_TOOLS:
            self._exact_failures.clear()
            self._same_tool_failures.clear()

        sig = (tool_name, args_h, res_h)
        stub_result: str | None = None
        if not is_error and len(result_str) >= IDENTICAL_STUB_MIN_CHARS:
            if sig in self._seen_large_results:
                args_preview = json.dumps(args, ensure_ascii=False)[:120]
                stub_result = json.dumps(
                    {
                        "success": True,
                        "deduplicated_stub": True,
                        "tool": tool_name,
                        "args_preview": args_preview,
                        "result_sha256_prefix": res_h,
                        "original_chars": len(result_str),
                        "note": "Identical large result omitted; refer to earlier output.",
                    },
                    ensure_ascii=False,
                )
            else:
                self._seen_large_results.add(sig)

        self._history.append(sig)
        period, laps = self._detect_cycle_laps()
        if laps >= self.no_progress_block_after:
            return GuardrailDecision(
                action="halt",
                message=f"Halted: detected {laps} identical no-progress laps (period={period}).",
                stub_result=stub_result,
            )
        if laps >= self.no_progress_warn_after:
            return GuardrailDecision(
                action="steer",
                message=(
                    f"You have repeated the same tool-call pattern {laps} times with identical output "
                    f"(period={period}). Change your approach or synthesize an answer now."
                ),
                stub_result=stub_result,
            )
        return GuardrailDecision(action="allow", stub_result=stub_result)


class RepetitionGuard:
    """Detects degenerate repeating text lines or n-gram loops."""

    def __init__(self, *, ngram_words: int = 8, max_repeats: int = 3) -> None:
        self.ngram_words = ngram_words
        self.max_repeats = max_repeats

    def is_repetitive(self, text: str) -> bool:
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 16]
        if lines:
            counts = Counter(lines)
            if counts.most_common(1)[0][1] >= self.max_repeats:
                return True
        words = text.split()
        if len(words) >= self.ngram_words * self.max_repeats:
            grams = [
                tuple(words[i : i + self.ngram_words])
                for i in range(len(words) - self.ngram_words + 1)
            ]
            if grams and Counter(grams).most_common(1)[0][1] >= self.max_repeats:
                return True
        return False


class EmptyResponseGuard:
    """Tracks consecutive empty responses and decides whether to nudge or abort."""

    def __init__(self, *, max_consecutive: int = 2) -> None:
        self.max_consecutive = max_consecutive
        self.consecutive = 0

    def record_empty(self) -> Literal["nudge", "abort"]:
        self.consecutive += 1
        return "abort" if self.consecutive >= self.max_consecutive else "nudge"

    def reset(self) -> None:
        self.consecutive = 0
