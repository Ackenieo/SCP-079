"""Local subprocess execution backend."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from son.backends.base import ExecResult, ExecutionBackend
from son.config import LocalBackendConfig


class LocalBackend(ExecutionBackend):
    name = "local"

    def __init__(self, config: LocalBackendConfig | None = None) -> None:
        self.config = config or LocalBackendConfig()

    def is_available(self) -> bool:
        return True

    def execute(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        timeout: int | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        effective_timeout = timeout or self.config.timeout_seconds
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(cwd) if cwd is not None else None,
                env=merged_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
            )
            return ExecResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                backend=self.name,
            )
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                exit_code=124,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=f"Command timed out after {effective_timeout}s",
                backend=self.name,
                timed_out=True,
            )
