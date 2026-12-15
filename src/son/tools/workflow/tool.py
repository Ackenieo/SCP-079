"""Workflow tool registration (todo_manage, clarify, vision_analyze)."""

from __future__ import annotations

from typing import Any

from son.tools.registry import ToolRegistry, ToolSpec
from son.tools.workflow.clarify import run_clarify
from son.tools.workflow.todo import TodoStore
from son.tools.workflow.vision import run_vision_analyze


def register_workflow_tools(
    registry: ToolRegistry,
    todo_store: TodoStore | None = None,
) -> TodoStore:
    default_todos = todo_store or TodoStore()

    def _handle_todo(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        store = ctx.get("todo_store") or default_todos
        return store.handle(args)

    registry.register(
        ToolSpec(
            name="todo_manage",
            toolset="workflow",
            description="Maintain a structured per-session task checklist (add, update, complete, remove, list).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "update", "complete", "remove", "list"],
                    },
                    "id": {"type": "string"},
                    "content": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed", "cancelled"],
                    },
                },
                "required": ["action"],
            },
            handler=_handle_todo,
        )
    )
    registry.register(
        ToolSpec(
            name="clarify",
            toolset="workflow",
            description="Ask the user a structured multiple-choice or freeform clarifying question.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "choices": {"type": "array", "items": {"type": "string"}},
                    "allow_freeform": {"type": "boolean"},
                },
                "required": ["question"],
            },
            handler=run_clarify,
        )
    )
    registry.register(
        ToolSpec(
            name="vision_analyze",
            toolset="workflow",
            description="Validate an image file and run multimodal visual inspection.",
            parameters={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["image_path"],
            },
            handler=run_vision_analyze,
        )
    )
    return default_todos
