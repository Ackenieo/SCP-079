"""Programmatic code execution tool registration (execute_code)."""

from __future__ import annotations

from typing import Any

from son.tools.code_exec.kernel import SandboxedCodeKernel
from son.tools.registry import ToolRegistry, ToolSpec


def register_code_exec_tools(
    registry: ToolRegistry,
    kernel: SandboxedCodeKernel | None = None,
) -> None:
    active_kernel = kernel or SandboxedCodeKernel()

    def _handle_exec(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return active_kernel.execute(
            str(args["code"]),
            input_data=args.get("input_data"),
            cwd=args.get("cwd") or ctx.get("workspace_dir"),
            timeout=args.get("timeout"),
        )

    registry.register(
        ToolSpec(
            name="execute_code",
            toolset="code_execution",
            description="Execute Python snippet in an env-scrubbed subprocess (receives input_data as DATA).",
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "input_data": {"type": "object"},
                    "cwd": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["code"],
            },
            handler=_handle_exec,
        )
    )
