"""Standard OpenAI-compatible HTTP chat completions client built on httpx."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from son.config import LLMConfig

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def trust_env_for_url(url: str) -> bool:
    """Bypass OS/env HTTP proxies for loopback targets."""
    host = (urlparse(url).hostname or "").strip().lower()
    if not host:
        return True
    return not (host in {"localhost", "::1", "0.0.0.0"} or host.startswith("127."))


class LLMError(RuntimeError):
    """Raised when the OpenAI-compatible endpoint fails after retries."""

    def __init__(self, message: str, *, status_code: int | None = None, response: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments_json: str

    def parsed_arguments(self) -> dict[str, Any]:
        if not self.arguments_json:
            return {}
        loaded = json.loads(self.arguments_json)
        if not isinstance(loaded, dict):
            raise ValueError(f"Tool arguments for {self.name!r} must decode to a JSON object")
        return loaded

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments_json},
        }


@dataclass(frozen=True)
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    content: str = ""
    reasoning: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    usage: LLMUsage = field(default_factory=LLMUsage)
    raw: dict[str, Any] = field(default_factory=dict)


def parse_openai_response(payload: dict[str, Any]) -> LLMResponse:
    """Normalize an OpenAI ``/chat/completions`` JSON payload."""
    choices = payload.get("choices") or []
    if not choices:
        raise LLMError("LLM response contained no choices")
    choice = choices[0]
    message = choice.get("message") or {}

    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )

    reasoning = (
        message.get("reasoning_content")
        or message.get("reasoning")
        or ""
    )

    raw_tool_calls = message.get("tool_calls") or []
    tool_calls: list[ToolCall] = []
    for idx, item in enumerate(raw_tool_calls):
        fn = item.get("function") or {}
        args = fn.get("arguments", "{}")
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        tool_calls.append(
            ToolCall(
                id=str(item.get("id") or f"call_{idx}"),
                name=str(fn.get("name") or ""),
                arguments_json=str(args),
            )
        )

    usage_raw = payload.get("usage") or {}
    usage = LLMUsage(
        prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
        completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        total_tokens=int(usage_raw.get("total_tokens") or 0),
    )

    return LLMResponse(
        content=str(content),
        reasoning=str(reasoning),
        tool_calls=tuple(tool_calls),
        finish_reason=str(choice.get("finish_reason") or "stop"),
        usage=usage,
        raw=payload,
    )


class OpenAICompatClient:
    """Pure OpenAI-compatible ``/chat/completions`` client (zero vendor OAuth)."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or LLMConfig()
        self._transport = transport
        self._sleep = sleep_fn
        # One pooled client per instance (httpx.Client is thread-safe); shared with ChatCompletionsTransport.
        self._http = httpx.Client(
            timeout=self.config.timeout_seconds,
            transport=transport,
            trust_env=trust_env_for_url(self.config.base_url),
        )

    def close(self) -> None:
        self._http.close()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        endpoint = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = self.config.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body: dict[str, Any] = {
            "model": model or self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"

        last_err: Exception | None = None
        attempts = self.config.max_retries + 1
        client = self._http
        for attempt in range(attempts):
            try:
                resp = client.post(endpoint, headers=headers, json=body)
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt + 1 < attempts:
                    self._sleep(min(2.0**attempt * 0.25, 4.0))
                    continue
                raise LLMError(f"LLM HTTP request failed: {exc}") from exc

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                last_err = LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                self._sleep(min(2.0**attempt * 0.25, 4.0))
                continue

            if resp.status_code >= 400:
                raise LLMError(
                    f"LLM endpoint error {resp.status_code}: {resp.text[:500]}",
                    status_code=resp.status_code,
                    response=resp,
                )

            return parse_openai_response(resp.json())

        raise LLMError(f"LLM request exhausted retries: {last_err}")
