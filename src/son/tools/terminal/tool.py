"""Terminal and background process tool registration (shell_exec, process_manage)."""

from __future__ import annotations

from typing import Any

from son.tools.registry import ToolRegistry, ToolSpec
from son.tools.terminal.guards import check_terminal_command
from son.tools.terminal.process_registry import ProcessRegistry


def register_terminal_tools(
    registry: ToolRegistry,
    process_registry: ProcessRegistry | None = None,
) -> ProcessRegistry:
    default_proc_reg = process_registry or ProcessRegistry()

    def _handle_shell_exec(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        command = str(args["command"])
        allowed, reason = check_terminal_command(command)
        if not allowed:
            return {"success": False, "blocked": True, "error": reason}

        cwd = args.get("cwd") or ctx.get("workspace_dir")
        if args.get("background"):
            preg = ctx.get("process_registry") or default_proc_reg
            return preg.start(command, cwd=cwd)

        backend = ctx.get("backend")
        if backend is None:
            return {"success": False, "error": "No execution backend configured in context"}
        timeout = int(args.get("timeout", 60))
        res = backend.execute(command, cwd=cwd, timeout=timeout)
        return {"success": res.exit_code == 0, **res.to_dict()}

    def _handle_process_manage(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        preg = ctx.get("process_registry") or default_proc_reg
        action = str(args["action"])
        if action == "list":
            return {"success": True, "processes": preg.list_processes()}
        pid = str(args.get("process_id") or "")
        if not pid:
            return {"success": False, "error": "Missing process_id"}
        if action == "poll":
            return preg.poll(pid)
        if action == "log":
            return preg.read_log(pid, tail_lines=int(args.get("tail_lines", 100)))
        if action == "write":
            return preg.write_stdin(pid, str(args.get("data", "")))
        if action == "wait":
            return preg.wait(pid, timeout=float(args.get("timeout", 10.0)))
        if action == "kill":
            return preg.kill(pid)
        return {"success": False, "error": f"Unknown process_manage action: {action}"}

    registry.register(
        ToolSpec(
            name="shell_exec",
            toolset="terminal",
            description="Execute a shell command synchronously on the active backend, or in background=true.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string"},
                    "timeout": {"type": "integer"},
                    "background": {"type": "boolean"},
                },
                "required": ["command"],
            },
            handler=_handle_shell_exec,
        )
    )
    registry.register(
        ToolSpec(
            name="process_manage",
            toolset="terminal",
            description="Inspect, poll, read logs, feed stdin, wait on, or kill background processes.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "poll", "log", "write", "wait", "kill"],
                    },
                    "process_id": {"type": "string"},
                    "tail_lines": {"type": "integer"},
                    "data": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["action"],
            },
            handler=_handle_process_manage,
        )
    )
    return default_proc_reg
