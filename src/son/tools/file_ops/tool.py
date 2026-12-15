"""File operations tool registration (read_file, write_file, patch_file, search_files)."""

from __future__ import annotations

from typing import Any

from son.agent.redaction import FileSafetyGuard
from son.tools.file_ops.paths import resolve_workspace_path
from son.tools.file_ops.patch import apply_patch, post_write_lint
from son.tools.file_ops.search import read_file_lines, search_files_structured
from son.tools.registry import ToolRegistry, ToolSpec


def register_file_tools(registry: ToolRegistry) -> None:
    def _handle_read(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return read_file_lines(
            args["path"],
            start_line=int(args.get("start_line", 1)),
            end_line=args.get("end_line"),
            max_chars=int(args.get("max_chars", 24_000)),
            numbered=bool(args.get("numbered", True)),
            ctx=ctx,
        )

    def _handle_write(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        raw_path = args["path"]
        guard = ctx.get("file_safety") or FileSafetyGuard(ctx.get("workspace_dir"))
        allowed, reason = guard.check_write_path(raw_path)
        if not allowed:
            return {"success": False, "blocked": True, "error": reason}

        path = resolve_workspace_path(raw_path, ctx)
        cp_mgr = ctx.get("checkpoint_manager")
        if cp_mgr is not None:
            cp_mgr.create([path], label="pre_write_file")
        path.parent.mkdir(parents=True, exist_ok=True)
        content = str(args["content"])
        path.write_text(content, encoding="utf-8")
        tracker = ctx.get("read_tracker")
        if tracker is not None:
            tracker.mark_read(path, content)
        res: dict[str, Any] = {
            "success": True,
            "path": str(path),
            "bytes_written": len(content.encode("utf-8")),
        }
        lint_warn = post_write_lint(path)
        if lint_warn:
            res["lint_warning"] = lint_warn
        return res

    def _handle_patch(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return apply_patch(
            args["path"],
            args["old_string"],
            args["new_string"],
            replace_all=bool(args.get("replace_all", False)),
            ctx=ctx,
        )

    def _handle_search(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return search_files_structured(
            args["pattern"],
            root=str(args.get("root", ".")),
            regex=bool(args.get("regex", False)),
            glob=str(args.get("glob", "*")),
            context_lines=int(args.get("context_lines", 0)),
            limit=int(args.get("limit", 50)),
            ctx=ctx,
        )

    registry.register(
        ToolSpec(
            name="read_file",
            toolset="file",
            description="Read a UTF-8 text file with optional line range and line numbers.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "max_chars": {"type": "integer"},
                    "numbered": {"type": "boolean"},
                },
                "required": ["path"],
            },
            handler=_handle_read,
        )
    )
    registry.register(
        ToolSpec(
            name="write_file",
            toolset="file",
            description="Write UTF-8 text content to a file with workspace guard, checkpoint, and syntax lint.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=_handle_write,
        )
    )
    registry.register(
        ToolSpec(
            name="patch_file",
            toolset="file",
            description="Surgically replace old_string with new_string using 3-tier fuzzy matching and post-write lint.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_string", "new_string"],
            },
            handler=_handle_patch,
        )
    )
    registry.register(
        ToolSpec(
            name="search_files",
            toolset="file",
            description="Search for substring or regex matches across text files with glob and context lines.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "root": {"type": "string"},
                    "regex": {"type": "boolean"},
                    "glob": {"type": "string"},
                    "context_lines": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["pattern"],
            },
            handler=_handle_search,
        )
    )
