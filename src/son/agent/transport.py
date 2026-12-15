"""Streaming & non-streaming OpenAI-compatible transport and <think> scrubber."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import httpx

from son.config import LLMConfig
from son.llm import (
    LLMError,
    LLMResponse,
    LLMUsage,
    OpenAICompatClient,
    ToolCall,
    parse_openai_response,
    trust_env_for_url,
)

_FENCE_RE = re.compile(r"```[\s\S]*?```", re.M)
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.I)


@dataclass(frozen=True)
class StreamCallbacks:
    on_text_delta: Callable[[str], None] | None = None
    on_reasoning_delta: Callable[[str], None] | None = None
    on_tool_call_delta: Callable[[int, str, str], None] | None = None


def scrub_think_tags(text: str) -> tuple[str, str]:
    """Extract <think>...</think> blocks outside fenced code blocks -> (clean_text, reasoning)."""
    if not text or "<think>" not in text.lower():
        return text, ""

    fences: list[tuple[int, int]] = [(m.start(), m.end()) for m in _FENCE_RE.finditer(text)]

    def _in_fence(pos: int) -> bool:
        return any(start <= pos < end for start, end in fences)

    extracted: list[str] = []
    out_parts: list[str] = []
    last_idx = 0
    for match in _THINK_RE.finditer(text):
        if _in_fence(match.start()):
            continue
        out_parts.append(text[last_idx : match.start()])
        inner = match.group(1).strip()
        if inner:
            extracted.append(inner)
        last_idx = match.end()
    out_parts.append(text[last_idx:])
    clean = "".join(out_parts).strip()
    reasoning = "\n\n".join(extracted)
    return clean, reasoning


def parse_sse_stream(
    lines: Iterable[str],
    callbacks: StreamCallbacks | None = None,
) -> LLMResponse:
    """Parse OpenAI SSE lines into a normalized LLMResponse."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, str]] = {}
    finish_reason = "stop"
    usage = LLMUsage()
    data_frames = 0
    non_empty_payloads = 0

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_frames += 1
        payload_str = line[5:].strip()
        if not payload_str:
            continue
        if payload_str == "[DONE]":
            break
        non_empty_payloads += 1
        chunk = json.loads(payload_str)

        usage_raw = chunk.get("usage")
        if isinstance(usage_raw, dict):
            usage = LLMUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                total_tokens=int(usage_raw.get("total_tokens") or 0),
            )

        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta") or {}

        c_delta = delta.get("content")
        if isinstance(c_delta, str) and c_delta:
            text_parts.append(c_delta)
            if callbacks and callbacks.on_text_delta:
                callbacks.on_text_delta(c_delta)

        r_delta = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(r_delta, str) and r_delta:
            reasoning_parts.append(r_delta)
            if callbacks and callbacks.on_reasoning_delta:
                callbacks.on_reasoning_delta(r_delta)

        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if tc.get("id"):
                slot["id"] = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] += str(fn["name"])
            if fn.get("arguments"):
                slot["arguments"] += str(fn["arguments"])
            if callbacks and callbacks.on_tool_call_delta:
                callbacks.on_tool_call_delta(idx, str(fn.get("name") or ""), str(fn.get("arguments") or ""))

    if data_frames > 0 and non_empty_payloads == 0:
        raise LLMError("stream_empty_frame: SSE stream contained only empty data frames")

    assembled_calls = tuple(
        ToolCall(
            id=slot["id"] or f"call_{idx}",
            name=slot["name"],
            arguments_json=slot["arguments"] or "{}",
        )
        for idx, slot in sorted(tool_acc.items())
    )
    return LLMResponse(
        content="".join(text_parts),
        reasoning="".join(reasoning_parts),
        tool_calls=assembled_calls,
        finish_reason=finish_reason,
        usage=usage,
    )


class ChatCompletionsTransport:
    """Unified chat transport supporting streaming SSE, non-streaming, and fallback overrides."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        client: OpenAICompatClient | None = None,
        transport: httpx.BaseTransport | None = None,
        stream: bool = False,
        reasoning_effort: str | None = None,
    ) -> None:
        if client is not None:
            self.config = client.config
            self._client = client
            self._transport = transport or client._transport
        else:
            self.config = config or LLMConfig()
            self._client = OpenAICompatClient(self.config, transport=transport)
            self._transport = transport
        # Reuse the client's connection pool unless a different transport was forced.
        self._http = (
            httpx.Client(
                timeout=self.config.timeout_seconds,
                transport=transport,
                trust_env=trust_env_for_url(self.config.base_url),
            )
            if client is not None and transport is not None
            else self._client._http
        )
        self.stream = stream
        self.reasoning_effort = reasoning_effort

    def send(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        callbacks: StreamCallbacks | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        use_stream = self.stream if stream is None else stream
        eff_base = (base_url or self.config.base_url).rstrip("/")
        eff_key = api_key if api_key is not None else self.config.resolve_api_key()
        eff_model = model or self.config.model
        eff_timeout = timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds

        # Delegate simple non-stream default calls directly to OpenAICompatClient when no overrides exist
        if (
            not use_stream
            and base_url is None
            and api_key is None
            and self.reasoning_effort is None
            and timeout_seconds is None
        ):
            return self._client.chat(messages, tools=tools, model=model)

        endpoint = f"{eff_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if eff_key:
            headers["Authorization"] = f"Bearer {eff_key}"

        body: dict[str, Any] = {
            "model": eff_model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": use_stream,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if use_stream:
            # Without this OpenAI-compatible servers (incl. vLLM) send no usage chunk and budgets see 0 tokens.
            body["stream_options"] = {"include_usage": True}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort

        def _send_with(http: httpx.Client) -> LLMResponse:
            if use_stream:
                with http.stream("POST", endpoint, headers=headers, json=body, timeout=eff_timeout) as resp:
                    if resp.status_code >= 400:
                        raw_err = resp.read().decode("utf-8", errors="replace")
                        raise LLMError(
                            f"LLM endpoint error {resp.status_code}: {raw_err[:500]}",
                            status_code=resp.status_code,
                            response=resp,
                        )
                    return parse_sse_stream(resp.iter_lines(), callbacks=callbacks)

            resp = http.post(endpoint, headers=headers, json=body, timeout=eff_timeout)
            if resp.status_code >= 400:
                raise LLMError(
                    f"LLM endpoint error {resp.status_code}: {resp.text[:500]}",
                    status_code=resp.status_code,
                    response=resp,
                )
            return parse_openai_response(resp.json())

        # Keep pooled client for matching proxy settings; fall back only when base_url switches loopback/proxy behavior.
        want_trust_env = trust_env_for_url(endpoint)
        if base_url is not None and want_trust_env != trust_env_for_url(self.config.base_url):
            with httpx.Client(
                timeout=eff_timeout,
                transport=self._transport,
                trust_env=want_trust_env,
            ) as http:
                return _send_with(http)
        return _send_with(self._http)
