"""Secret & optional PHI redaction plus workspace & destructive-command safety guards."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.I), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\b(?:postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://[^\s:@/]+:[^\s@/]+@"), "[REDACTED_DB_CREDS]@"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bbot\d{6,}:[A-Za-z0-9_-]{20,}\b"), "[REDACTED_TELEGRAM_TOKEN]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
)

_PHI_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[REDACTED_PHONE]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[REDACTED_NATIONAL_ID]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
)

_DANGEROUS_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("root_recursive_delete", re.compile(r"\brm\s+-[a-z]*r[a-z]*f[a-z]*\s+/(?:\s|$|\*)", re.I)),
    ("windows_drive_format", re.compile(r"\bformat\s+[a-z]:", re.I)),
    ("mkfs_disk", re.compile(r"\bmkfs\.[a-z0-9]+\b", re.I)),
    ("raw_disk_dd", re.compile(r"\bdd\s+.*\bof=/dev/(?:sd|nvme|vd|hd)", re.I)),
    ("fork_bomb", re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;")),
)


def redact_text(text: str, *, redact_phi: bool = False) -> str:
    """Scrub API keys, bearer tokens, DB passwords, private keys, and optional PHI."""
    if not text:
        return text
    out = text
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    if redact_phi:
        for pat, repl in _PHI_PATTERNS:
            out = pat.sub(repl, out)
    return out


def redact_mapping(value: Any, *, redact_phi: bool = False) -> Any:
    if isinstance(value, str):
        return redact_text(value, redact_phi=redact_phi)
    if isinstance(value, dict):
        return {k: redact_mapping(v, redact_phi=redact_phi) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_mapping(v, redact_phi=redact_phi) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_mapping(v, redact_phi=redact_phi) for v in value)
    return value


def redact_trajectory_messages(
    messages: list[dict[str, Any]], *, redact_phi: bool = False
) -> list[dict[str, Any]]:
    return [redact_mapping(m, redact_phi=redact_phi) for m in messages]


class FileSafetyGuard:
    """Enforces workspace boundaries on file writes and blocks catastrophic shell commands."""

    def __init__(
        self,
        workspace_dir: str | Path | None = None,
        *,
        confirm_outside_write: Callable[[Path], bool] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir else None
        self.confirm_outside_write = confirm_outside_write

    def check_write_path(self, target_path: str | Path) -> tuple[bool, str]:
        if self.workspace_dir is None:
            return True, ""
        p = Path(target_path).expanduser()
        if not p.is_absolute():
            p = self.workspace_dir / p
        resolved = p.resolve()
        try:
            resolved.relative_to(self.workspace_dir)
            return True, ""
        except ValueError:
            if self.confirm_outside_write is not None and self.confirm_outside_write(resolved):
                return True, ""
            return False, (
                f"FileSafetyGuard blocked write outside workspace ({self.workspace_dir}): {resolved}"
            )

    @staticmethod
    def check_shell_command(command: str) -> tuple[bool, str]:
        for name, pat in _DANGEROUS_SHELL_PATTERNS:
            if pat.search(command):
                return False, f"FileSafetyGuard blocked dangerous shell command ({name})"
        return True, ""
