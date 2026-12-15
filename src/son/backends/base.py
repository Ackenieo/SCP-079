"""Execution backend interface and normalized result type."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    backend: str
    timed_out: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "backend": self.backend,
            "timed_out": self.timed_out,
        }


class ExecutionBackend(ABC):
    """Abstract command execution backend."""

    name: str

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def execute(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        timeout: int = 60,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        ...
