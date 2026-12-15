"""Auxiliary side-LLM client with circuit breaker, JSON retry, and session title generation."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from son.llm import LLMUsage, OpenAICompatClient

AuxiliaryTask = Literal[
    "compression",
    "title",
    "curator",
    "session_search",
    "patient_sim",
    "judge",
    "vision",
]

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.I)


class AuxiliaryHealth:
    """Simple circuit breaker for side-LLM calls."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_seconds: float = 60.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures = 0
        self._open_until = 0.0

    def is_healthy(self, *, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if self._failures >= self.failure_threshold and ts < self._open_until:
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open_until = ts + self.cooldown_seconds


@dataclass
class AuxAccounting:
    calls_by_task: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def record(self, task: str, usage: LLMUsage) -> None:
        self.calls_by_task[task] += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.total_tokens += usage.total_tokens


class AuxiliaryClient:
    """Routes side-LLM tasks (compression, titles, curator, judge) with JSON repair."""

    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        *,
        task_models: dict[str, str] | None = None,
        health: AuxiliaryHealth | None = None,
    ) -> None:
        self.client = client
        self.task_models = dict(task_models or {})
        self.health = health or AuxiliaryHealth()
        self.accounting = AuxAccounting()

    def complete(
        self,
        task: AuxiliaryTask,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.1,
    ) -> str:
        if self.client is None:
            raise RuntimeError("No OpenAICompatClient configured for AuxiliaryClient")
        if not self.health.is_healthy():
            raise RuntimeError("AuxiliaryClient circuit breaker is open")
        model = self.task_models.get(task)
        try:
            resp = self.client.chat(messages, model=model, temperature=temperature)
            self.health.record_success()
            self.accounting.record(task, resp.usage)
            return resp.content
        except Exception:
            self.health.record_failure()
            raise

    def complete_json(
        self,
        task: AuxiliaryTask,
        messages: list[dict[str, Any]],
        *,
        max_parse_retries: int = 2,
    ) -> Any:
        working = [dict(m) for m in messages]
        last_err: Exception | None = None
        for _ in range(max_parse_retries + 1):
            raw = self.complete(task, working).strip()
            m = _JSON_FENCE_RE.match(raw)
            candidate = m.group(1).strip() if m else raw
            try:
                return json.loads(candidate)
            except json.JSONDecodeError as exc:
                last_err = exc
                working.append({"role": "assistant", "content": raw})
                working.append(
                    {
                        "role": "user",
                        "content": f"Your response was not valid JSON ({exc}). Return strictly valid JSON only.",
                    }
                )
        raise ValueError(f"AuxiliaryClient failed to obtain valid JSON after retries: {last_err}")


def generate_session_title(
    first_user: str,
    first_assistant: str = "",
    *,
    aux_client: AuxiliaryClient | None = None,
    max_chars: int = 60,
) -> str:
    """Generate a concise session title via AuxiliaryClient or deterministic fallback."""
    if aux_client is not None and aux_client.client is not None and aux_client.health.is_healthy():
        try:
            title = aux_client.complete(
                "title",
                [
                    {
                        "role": "system",
                        "content": "Summarize the conversation topic in <= 8 words without quotes.",
                    },
                    {
                        "role": "user",
                        "content": f"User: {first_user[:400]}\nAssistant: {first_assistant[:400]}",
                    },
                ],
            ).strip()
            if title:
                return title.splitlines()[0][:max_chars]
        except Exception:
            pass

    cleaned = " ".join(first_user.strip().split())
    if not cleaned:
        return "Untitled Session"
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."
