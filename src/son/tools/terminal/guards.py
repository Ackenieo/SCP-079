"""Terminal secret-env scrubbing and destructive-command guards."""

from __future__ import annotations

import os
from typing import Mapping

from son.agent.redaction import FileSafetyGuard

_DEFAULT_BLOCKED_ENV_PATTERNS = (
    "_API_KEY",
    "_SECRET",
    "_TOKEN",
    "_PASSWORD",
    "OPENAI_API_KEY",
    "AWS_SECRET",
)


def scrub_child_env(
    extra_env: Mapping[str, str] | None = None,
    *,
    allowlist: set[str] | frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Build a child process env removing secret vars unless explicitly allowlisted."""
    cleaned: dict[str, str] = {}
    for k, v in os.environ.items():
        up = k.upper()
        if k in allowlist or up in allowlist:
            cleaned[k] = v
            continue
        if any(pat in up for pat in _DEFAULT_BLOCKED_ENV_PATTERNS):
            continue
        cleaned[k] = v
    if extra_env:
        cleaned.update({str(k): str(v) for k, v in extra_env.items()})
    return cleaned


def check_terminal_command(command: str) -> tuple[bool, str]:
    return FileSafetyGuard.check_shell_command(command)
