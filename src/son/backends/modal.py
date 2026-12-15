"""Modal cloud sandbox execution backend."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from son.backends.base import ExecResult, ExecutionBackend
from son.config import ModalBackendConfig


class ModalBackend(ExecutionBackend):
    name = "modal"

    def __init__(self, config: ModalBackendConfig | None = None) -> None:
        self.config = config or ModalBackendConfig()

    def is_available(self) -> bool:
        has_cli = shutil.which("modal") is not None
        has_creds = bool(
            os.environ.get(self.config.token_id_env)
            and os.environ.get(self.config.token_secret_env)
        )
        return has_cli and has_creds

    def build_command(self, command: str) -> list[str]:
        return [
            "modal",
            "shell",
            "--app",
            self.config.app_name,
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
                stderr="Modal CLI or MODAL_TOKEN_ID/MODAL_TOKEN_SECRET unavailable",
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
                stderr=f"Modal execution timed out after {timeout}s",
                backend=self.name,
                timed_out=True,
            )
