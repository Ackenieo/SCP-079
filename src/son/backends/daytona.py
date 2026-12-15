"""Daytona cloud workspace execution backend."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from son.backends.base import ExecResult, ExecutionBackend
from son.config import DaytonaBackendConfig


class DaytonaBackend(ExecutionBackend):
    name = "daytona"

    def __init__(self, config: DaytonaBackendConfig | None = None) -> None:
        self.config = config or DaytonaBackendConfig()

    def is_available(self) -> bool:
        has_cli = shutil.which("daytona") is not None
        has_key = bool(os.environ.get(self.config.api_key_env))
        return has_cli and has_key

    def build_command(self, command: str) -> list[str]:
        return [
            "daytona",
            "exec",
            "--target",
            self.config.target,
            "--",
            "sh",
            "-lc",
            command,
        ]

    def execute(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        timeout: int = 120,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        if not self.is_available():
            return ExecResult(
                exit_code=127,
                stdout="",
                stderr="Daytona CLI or DAYTONA_API_KEY unavailable",
                backend=self.name,
            )
        merged = os.environ.copy()
        if env:
            merged.update(env)
        try:
            proc = subprocess.run(
                self.build_command(command),
                cwd=str(cwd) if cwd is not None else None,
                env=merged,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return ExecResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                backend=self.name,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(
                exit_code=124,
                stdout="",
                stderr=f"Daytona execution timed out after {timeout}s",
                backend=self.name,
                timed_out=True,
            )
