"""Priority-ordered API error taxonomy, recovery hints, and backoff math."""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Any, Mapping


class FailoverReason(enum.Enum):
    auth = "auth"
    auth_permanent = "auth_permanent"
    billing = "billing"
    rate_limit = "rate_limit"
    upstream_rate_limit = "upstream_rate_limit"
    overloaded = "overloaded"
    server_error = "server_error"
    timeout = "timeout"
    ssl_cert_verification = "ssl_cert_verification"
    context_overflow = "context_overflow"
    payload_too_large = "payload_too_large"
    model_not_found = "model_not_found"
    content_policy_blocked = "content_policy_blocked"
    guardrail_blocked = "guardrail_blocked"
    format_error = "format_error"
    role_alternation = "role_alternation"
    reasoning_configuration = "reasoning_configuration"
    stream_empty_frame = "stream_empty_frame"
    unknown = "unknown"


@dataclass(frozen=True)
class ClassifiedError:
    reason: FailoverReason
    status_code: int | None = None
    message: str = ""
    retryable: bool = True
    should_compress: bool = False
    should_rotate_credential: bool = False
    should_fallback: bool = False
    should_disable_streaming: bool = False
    should_merge_roles: bool = False
    retry_after_seconds: float | None = None


_CONTEXT_OVERFLOW_RE = re.compile(
    r"context[_ ]length|maximum context|too many tokens|token limit|reduce.*messages|prompt is too long",
    re.I,
)
_ROLE_ALT_RE = re.compile(
    r"role.*alternat|roles must alternate|consecutive.*(user|assistant)|after the roles",
    re.I,
)
_BILLING_RE = re.compile(
    r"insufficient[_ ]quota|credit balance|billing|payment required|exceeded your current quota",
    re.I,
)
_GUARDRAIL_RE = re.compile(r"guardrail|prompt[- ]injection|jailbreak detected", re.I)
_CONTENT_POLICY_RE = re.compile(r"content[- ]policy|safety filter|unsafe content|moderat", re.I)
_REASONING_CFG_RE = re.compile(r"reasoning_effort|reasoning.*unsupported|thinking.*not supported", re.I)
_UPSTREAM_RATE_RE = re.compile(r"upstream.*(429|rate[_ ]limit|throttl)", re.I)
_SSL_RE = re.compile(r"certificate verify failed|ssl.*cert|tls", re.I)
_TIMEOUT_RE = re.compile(r"timed?\s*out|readtimeout|connecttimeout", re.I)


def parse_retry_after(headers: Mapping[str, str] | None, message: str = "") -> float | None:
    if headers:
        for k, v in headers.items():
            if k.lower() == "retry-after":
                try:
                    return max(0.0, float(v.strip()))
                except ValueError:
                    pass
    m = re.search(r"retry[- ]after[:\s]+(\d+(?:\.\d+)?)\s*s?", message, re.I)
    if m:
        return max(0.0, float(m.group(1)))
    return None


def classify_error(
    exc_or_status: Exception | int | None,
    message: str = "",
    *,
    headers: Mapping[str, str] | None = None,
) -> ClassifiedError:
    """Classify an API exception or HTTP status code into actionable recovery flags."""
    status_code: int | None = None
    msg = message
    if isinstance(exc_or_status, int):
        status_code = exc_or_status
    elif exc_or_status is not None:
        if not msg:
            msg = str(exc_or_status)
        sc = getattr(exc_or_status, "status_code", None)
        if isinstance(sc, int):
            status_code = sc
        resp = getattr(exc_or_status, "response", None)
        if status_code is None and resp is not None:
            status_code = getattr(resp, "status_code", None)
            if headers is None:
                headers = getattr(resp, "headers", None)
    if status_code is None and msg:
        m_code = re.search(r"\b(?:LLM endpoint error|HTTP)\s+(\d{3})\b", msg)
        if m_code:
            status_code = int(m_code.group(1))

    retry_after = parse_retry_after(headers, msg)

    if _SSL_RE.search(msg):
        return ClassifiedError(
            reason=FailoverReason.ssl_cert_verification,
            status_code=status_code,
            message=msg,
            retryable=False,
        )

    if _TIMEOUT_RE.search(msg) or (
        exc_or_status is not None and "Timeout" in type(exc_or_status).__name__
    ):
        return ClassifiedError(
            reason=FailoverReason.timeout,
            status_code=status_code,
            message=msg,
            retryable=True,
            retry_after_seconds=retry_after,
        )

    if "stream_empty_frame" in msg.lower():
        return ClassifiedError(
            reason=FailoverReason.stream_empty_frame,
            status_code=status_code,
            message=msg,
            retryable=True,
            should_disable_streaming=True,
        )

    if status_code == 413:
        return ClassifiedError(
            reason=FailoverReason.payload_too_large,
            status_code=413,
            message=msg,
            retryable=True,
            should_compress=True,
        )

    if _CONTEXT_OVERFLOW_RE.search(msg):
        return ClassifiedError(
            reason=FailoverReason.context_overflow,
            status_code=status_code,
            message=msg,
            retryable=True,
            should_compress=True,
        )

    if _ROLE_ALT_RE.search(msg):
        return ClassifiedError(
            reason=FailoverReason.role_alternation,
            status_code=status_code,
            message=msg,
            retryable=True,
            should_merge_roles=True,
        )

    if status_code == 402 or _BILLING_RE.search(msg):
        return ClassifiedError(
            reason=FailoverReason.billing,
            status_code=status_code,
            message=msg,
            retryable=True,
            should_rotate_credential=True,
            should_fallback=True,
        )

    if status_code in (401, 403):
        if _GUARDRAIL_RE.search(msg):
            return ClassifiedError(
                reason=FailoverReason.guardrail_blocked,
                status_code=status_code,
                message=msg,
                retryable=False,
            )
        if "permanent" in msg.lower() or "revoked" in msg.lower():
            return ClassifiedError(
                reason=FailoverReason.auth_permanent,
                status_code=status_code,
                message=msg,
                retryable=False,
            )
        return ClassifiedError(
            reason=FailoverReason.auth,
            status_code=status_code,
            message=msg,
            retryable=True,
            should_rotate_credential=True,
        )

    if status_code == 429 or "rate limit" in msg.lower() or "too many requests" in msg.lower():
        if _UPSTREAM_RATE_RE.search(msg):
            return ClassifiedError(
                reason=FailoverReason.upstream_rate_limit,
                status_code=status_code or 429,
                message=msg,
                retryable=True,
                should_fallback=True,
                retry_after_seconds=retry_after,
            )
        return ClassifiedError(
            reason=FailoverReason.rate_limit,
            status_code=status_code or 429,
            message=msg,
            retryable=True,
            should_rotate_credential=True,
            retry_after_seconds=retry_after,
        )

    if status_code == 404 or "model not found" in msg.lower():
        return ClassifiedError(
            reason=FailoverReason.model_not_found,
            status_code=status_code or 404,
            message=msg,
            retryable=True,
            should_fallback=True,
        )

    if status_code in (503, 529) or "overloaded" in msg.lower():
        return ClassifiedError(
            reason=FailoverReason.overloaded,
            status_code=status_code,
            message=msg,
            retryable=True,
            should_fallback=True,
            retry_after_seconds=retry_after,
        )

    if status_code is not None and status_code >= 500:
        return ClassifiedError(
            reason=FailoverReason.server_error,
            status_code=status_code,
            message=msg,
            retryable=True,
            retry_after_seconds=retry_after,
        )

    if _GUARDRAIL_RE.search(msg):
        return ClassifiedError(
            reason=FailoverReason.guardrail_blocked,
            status_code=status_code,
            message=msg,
            retryable=False,
        )

    if _CONTENT_POLICY_RE.search(msg):
        return ClassifiedError(
            reason=FailoverReason.content_policy_blocked,
            status_code=status_code,
            message=msg,
            retryable=False,
        )

    if _REASONING_CFG_RE.search(msg):
        return ClassifiedError(
            reason=FailoverReason.reasoning_configuration,
            status_code=status_code,
            message=msg,
            retryable=True,
        )

    if status_code == 400:
        return ClassifiedError(
            reason=FailoverReason.format_error,
            status_code=400,
            message=msg,
            retryable=False,
        )

    return ClassifiedError(
        reason=FailoverReason.unknown,
        status_code=status_code,
        message=msg,
        retryable=True,
        retry_after_seconds=retry_after,
    )


def compute_backoff(
    attempt: int,
    *,
    base: float = 0.25,
    cap: float = 15.0,
    retry_after: float | None = None,
) -> float:
    exp = min(cap, base * (2.0 ** max(0, attempt)))
    if retry_after is not None:
        return min(cap, max(exp, retry_after))
    return exp
