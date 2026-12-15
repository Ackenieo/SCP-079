"""Isolated Python code-execution kernel for batch data cleaning and analysis."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from son.tools.terminal.guards import scrub_child_env

_HARNESS_PRELUDE = """
import json, sys
try:
    DATA = json.loads(sys.stdin.read() or "null")
except Exception:
    DATA = None
"""


class SandboxedCodeKernel:
    """Runs bounded Python code snippets in a scrubbed-env subprocess."""

    def __init__(self, *, default_timeout: int = 30) -> None:
        self.default_timeout = default_timeout

    def execute(
        self,
        code: str,
        *,
        input_data: Any = None,
        cwd: str | Path | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        eff_timeout = timeout or self.default_timeout
        script = f"{_HARNESS_PRELUDE}\n{code}"
        stdin_payload = json.dumps(input_data, ensure_ascii=False)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                input=stdin_payload,
                cwd=str(cwd) if cwd is not None else None,
                env=scrub_child_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=eff_timeout,
            )
            return {
                "success": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "exit_code": 124,
                "stdout": "",
                "stderr": f"Code execution timed out after {eff_timeout}s",
                "timed_out": True,
            }
