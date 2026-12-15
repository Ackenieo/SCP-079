"""SSH remote host execution backend."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from son.backends.base import ExecResult, ExecutionBackend
from son.config import SSHBackendConfig


class SSHBackend(ExecutionBackend):
    name = "ssh"

    def __init__(self, config: SSHBackendConfig | None = None) -> None:
        self.config = config or SSHBackendConfig()

    def is_available(self) -> bool:
        return bool(
            shutil.which("ssh")
            and self.config.host.strip()
            and self.config.user.strip()
        )

    def build_command(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
    ) -> list[str]:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"StrictHostKeyChecking={self.config.strict_host_key_checking}",
            "-p",
            str(self.config.port),
        ]
        key_path = os.environ.get(self.config.key_path_env, "").strip()
        if key_path:
            cmd.extend(["-i", key_path])
        target = f"{self.config.user}@{self.config.host}"
        remote_cmd = f"cd {shlex.quote(str(cwd))} && {command}" if cwd else command
        cmd.extend([target, remote_cmd])
        return cmd

    def execute(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        timeout: int = 60,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        if not self.is_available():
            return ExecResult(
                exit_code=127,
                stdout="",
                stderr="SSH unavailable (missing ssh binary, host, or user)",
                backend=self.name,
            )
        del env  # remote env forwarding disabled by default for secret safety
        try:
            proc = subprocess.run(
                self.build_command(command, cwd=cwd),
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
                stderr=f"SSH execution timed out after {timeout}s",
                backend=self.name,
                timed_out=True,
            )
