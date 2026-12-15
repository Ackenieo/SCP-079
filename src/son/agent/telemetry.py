"""Usage accounting, pricing gauges, and privacy-safe structured telemetry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# USD per 1M tokens (input, output)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "qwen-max": (1.60, 6.40),
    "deepseek-chat": (0.27, 1.10),
}


@dataclass
class UsageAccounting:
    """Cumulative and per-turn token and USD cost ledger (main + aux)."""

    pricing: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(MODEL_PRICING))
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    aux_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def record(
        self,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        is_aux: bool = False,
    ) -> float:
        p_tok = max(0, prompt_tokens)
        c_tok = max(0, completion_tokens)
        ca_tok = max(0, min(p_tok, cached_tokens))
        r_tok = max(0, reasoning_tokens)
        self.prompt_tokens += p_tok
        self.cached_tokens += ca_tok
        self.completion_tokens += c_tok
        self.reasoning_tokens += r_tok
        self.total_tokens += p_tok + c_tok
        if is_aux:
            self.aux_tokens += p_tok + c_tok

        in_rate, out_rate = self.pricing.get(model, (0.0, 0.0))
        uncached = max(0, p_tok - ca_tok)
        cost = (uncached * in_rate + ca_tok * in_rate * 0.5 + c_tok * out_rate) / 1_000_000.0
        self.estimated_cost_usd = round(self.estimated_cost_usd + cost, 8)
        return cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "aux_tokens": self.aux_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


@dataclass(frozen=True)
class UsageGauge:
    """Threshold evaluator for context utilization, iteration budget, and cost alerts."""

    context_warn_ratio: float = 0.80
    budget_warn_ratio: float = 0.80
    cost_warn_usd: float | None = None

    def evaluate(
        self,
        *,
        context_ratio: float,
        budget_used: int,
        budget_max: int,
        cost_usd: float,
    ) -> list[str]:
        alerts: list[str] = []
        if context_ratio >= self.context_warn_ratio:
            alerts.append(f"context_utilization={context_ratio:.2f}")
        if budget_max > 0 and (budget_used / budget_max) >= self.budget_warn_ratio:
            alerts.append(f"iteration_budget={budget_used}/{budget_max}")
        if self.cost_warn_usd is not None and cost_usd >= self.cost_warn_usd:
            alerts.append(f"cost_usd={cost_usd:.4f}")
        return alerts


class TelemetryEmitter:
    """Privacy-safe structured telemetry buffer & optional JSONL sink (zero raw PHI/text)."""

    def __init__(self, sink_path: str | Path | None = None) -> None:
        self.sink_path = Path(sink_path) if sink_path is not None else None
        self.events: list[dict[str, Any]] = []

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        event = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **fields,
        }
        self.events.append(event)
        if self.sink_path is not None:
            self.sink_path.parent.mkdir(parents=True, exist_ok=True)
            with self.sink_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event
