"""Security & lifecycle extension shell (ModelHook, ToolMiddleware, GatewayHook)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

HookAction = Literal["allow", "block", "modify"]


def _safe_call(fn: Any, *args: Any) -> Any:
    """Run one external hook; a crashing hook is logged and skipped instead of killing the turn."""
    try:
        return fn(*args)
    except Exception:
        logger.exception("Hook %r raised; skipping it", getattr(fn, "__qualname__", fn))
        return None


@dataclass(frozen=True)
class HookDecision:
    """Result returned by a lifecycle hook or middleware."""

    action: HookAction = "allow"
    message: str = ""
    payload: Any = None


@runtime_checkable
class ModelHook(Protocol):
    """Reserved pre/post LLM call hook interface for future security guardrails."""

    def pre_llm_call(self, messages: list[dict[str, Any]], context: dict[str, Any]) -> HookDecision | None:
        ...

    def post_llm_call(self, response: Any, context: dict[str, Any]) -> None:
        ...

    def transform_llm_output(self, content: str, context: dict[str, Any]) -> str | None:
        ...


@runtime_checkable
class ToolMiddleware(Protocol):
    """Reserved pre/post tool execution middleware for interception & auditing."""

    def pre_tool_call(
        self, tool_name: str, args: dict[str, Any], context: dict[str, Any]
    ) -> HookDecision | None:
        ...

    def post_tool_call(
        self, tool_name: str, args: dict[str, Any], result: str, context: dict[str, Any]
    ) -> None:
        ...

    def transform_tool_result(
        self, tool_name: str, args: dict[str, Any], result: str, context: dict[str, Any]
    ) -> str | None:
        ...


@runtime_checkable
class GatewayHook(Protocol):
    """Reserved inbound gateway guard hook."""

    def pre_gateway_dispatch(
        self, platform: str, user_id: str, text: str, context: dict[str, Any]
    ) -> HookDecision | None:
        ...


@dataclass
class HookBus:
    """Zero-overhead pass-through bus when empty; fail-closed when a hook blocks."""

    model_hooks: list[Any] = field(default_factory=list)
    tool_middlewares: list[Any] = field(default_factory=list)
    gateway_hooks: list[Any] = field(default_factory=list)
    enabled: bool = True

    def register_model_hook(self, hook: Any) -> None:
        self.model_hooks.append(hook)

    def register_tool_middleware(self, middleware: Any) -> None:
        self.tool_middlewares.append(middleware)

    def register_gateway_hook(self, hook: Any) -> None:
        self.gateway_hooks.append(hook)

    def run_pre_llm_call(
        self, messages: list[dict[str, Any]], context: dict[str, Any]
    ) -> HookDecision:
        if not self.enabled or not self.model_hooks:
            return HookDecision(action="allow")
        extra_context_chunks: list[str] = []
        for hook in self.model_hooks:
            fn = getattr(hook, "pre_llm_call", None)
            if fn is None:
                continue
            decision = _safe_call(fn, messages, context)
            if decision is None:
                continue
            if decision.action == "block":
                return decision
            if decision.action == "modify" and decision.payload is not None:
                extra_context_chunks.append(str(decision.payload))
        if extra_context_chunks:
            return HookDecision(action="modify", payload="\n".join(extra_context_chunks))
        return HookDecision(action="allow")

    def run_post_llm_call(self, response: Any, context: dict[str, Any]) -> None:
        if not self.enabled or not self.model_hooks:
            return
        for hook in self.model_hooks:
            fn = getattr(hook, "post_llm_call", None)
            if fn is not None:
                _safe_call(fn, response, context)

    def run_transform_llm_output(self, content: str, context: dict[str, Any]) -> str:
        if not self.enabled or not self.model_hooks:
            return content
        current = content
        for hook in self.model_hooks:
            fn = getattr(hook, "transform_llm_output", None)
            if fn is None:
                continue
            updated = _safe_call(fn, current, context)
            if isinstance(updated, str):
                current = updated
        return current

    def run_pre_tool_call(
        self, tool_name: str, args: dict[str, Any], context: dict[str, Any]
    ) -> HookDecision:
        if not self.enabled or not self.tool_middlewares:
            return HookDecision(action="allow")
        current_args = dict(args)
        modified = False
        for mw in self.tool_middlewares:
            fn = getattr(mw, "pre_tool_call", None)
            if fn is None:
                continue
            decision = _safe_call(fn, tool_name, current_args, context)
            if decision is None:
                continue
            if decision.action == "block":
                return decision
            if decision.action == "modify" and isinstance(decision.payload, dict):
                current_args = decision.payload
                modified = True
        if modified:
            return HookDecision(action="modify", payload=current_args)
        return HookDecision(action="allow")

    def run_transform_tool_result(
        self, tool_name: str, args: dict[str, Any], result: str, context: dict[str, Any]
    ) -> str:
        if not self.enabled or not self.tool_middlewares:
            return result
        current = result
        for mw in self.tool_middlewares:
            fn = getattr(mw, "transform_tool_result", None)
            if fn is None:
                continue
            updated = _safe_call(fn, tool_name, args, current, context)
            if isinstance(updated, str):
                current = updated
        return current

    def run_post_tool_call(
        self, tool_name: str, args: dict[str, Any], result: str, context: dict[str, Any]
    ) -> None:
        if not self.enabled or not self.tool_middlewares:
            return
        for mw in self.tool_middlewares:
            fn = getattr(mw, "post_tool_call", None)
            if fn is not None:
                _safe_call(fn, tool_name, args, result, context)

    def run_pre_gateway_dispatch(
        self, platform: str, user_id: str, text: str, context: dict[str, Any]
    ) -> HookDecision:
        if not self.enabled or not self.gateway_hooks:
            return HookDecision(action="allow")
        current_text = text
        modified = False
        for hook in self.gateway_hooks:
            fn = getattr(hook, "pre_gateway_dispatch", None)
            if fn is None:
                continue
            decision = _safe_call(fn, platform, user_id, current_text, context)
            if decision is None:
                continue
            if decision.action == "block":
                return decision
            if decision.action == "modify" and isinstance(decision.payload, str):
                current_text = decision.payload
                modified = True
        if modified:
            return HookDecision(action="modify", payload=current_text)
        return HookDecision(action="allow")
