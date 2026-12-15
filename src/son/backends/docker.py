"""Docker isolated container execution backend."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from son.backends.base import ExecResult, ExecutionBackend
from son.config import DockerBackendConfig


class DockerBackend(ExecutionBackend):
    name = "docker"

    def __init__(self, config: DockerBackendConfig | None = None) -> None:
        self.config = config or DockerBackendConfig()

    def is_available(self) -> bool:
        return shutil.which("docker") is not None

    def build_command(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> list[str]:
        cmd = ["docker", "run", "--rm"]
        if not self.config.network_enabled:
            cmd.extend(["--network", "none"])
        if self.config.memory_limit:
            cmd.extend(["--memory", self.config.memory_limit])
        for vol in self.config.volumes:
            cmd.extend(["-v", vol])
        if cwd is not None:
            resolved = str(Path(cwd).resolve())
            cmd.extend(["-v", f"{resolved}:/workspace", "-w", "/workspace"])
        if env:
            for k, v in sorted(env.items()):
                cmd.extend(["-e", f"{k}={v}"])
        cmd.extend([self.config.image, "sh", "-lc", command])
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
                stderr="docker executable not found on PATH",
                backend=self.name,
            )
        argv = self.build_command(command, cwd=cwd, env=env)
        try:
            proc = subprocess.run(
                argv,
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
                stderr=f"Docker execution timed out after {timeout}s",
                backend=self.name,
                timed_out=True,
            )
