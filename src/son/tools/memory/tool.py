"""Memory & session search tool registration (companion mode only)."""

from __future__ import annotations

from typing import Any

from son.tools.registry import ToolRegistry, ToolSpec


def _is_companion_mode(ctx: dict[str, Any]) -> bool:
    return ctx.get("mode", "companion") == "companion"


def register_memory_tools(registry: ToolRegistry) -> None:
    def _handle_memory_manage(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mem = ctx.get("memory")
        if mem is None:
            return {"success": False, "error": "Memory store unavailable"}
        target = args.get("target", "memory")
        sid = str(ctx.get("session_id", ""))
        tainted = bool(ctx.get("tainted", False))
        operations = args.get("operations")
        if isinstance(operations, list) and operations:
            return mem.apply_soft_operations(
                target=target,
                operations=operations,
                source_session_id=sid,
                tainted=tainted,
            )
        return mem.write_soft(
            action=args["action"],
            target=target,
            content=args.get("content", ""),
            old_text=args.get("old_text", ""),
            source_session_id=sid,
            tainted=tainted,
        )

    def _handle_clinical_facts_propose(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mem = ctx.get("memory")
        if mem is None:
            return {"success": False, "error": "Memory store unavailable"}
        return mem.propose_clinical(
            category=args["category"],
            value=args["value"],
            action=args.get("action", "add"),
            source_session_id=str(ctx.get("session_id", "")),
            tainted=bool(ctx.get("tainted", False)),
        )

    def _handle_session_search(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        state = ctx.get("state")
        if state is None:
            return {"success": False, "error": "StateStore unavailable"}
        rows = state.search_messages(args["query"], limit=int(args.get("limit", 10)))
        return {"success": True, "results": rows}

    registry.register(
        ToolSpec(
            name="memory_manage",
            toolset="memory",
            description="Manage soft persona memory or user preferences (MEMORY.md / USER.md).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "replace", "remove"]},
                    "target": {"type": "string", "enum": ["memory", "user"]},
                    "content": {"type": "string"},
                    "old_text": {"type": "string"},
                    "operations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string", "enum": ["add", "replace", "remove"]},
                                "content": {"type": "string"},
                                "old_text": {"type": "string"},
                            },
                            "required": ["action"],
                        },
                    },
                },
            },
            handler=_handle_memory_manage,
            check_fn=_is_companion_mode,
        )
    )
    registry.register(
        ToolSpec(
            name="clinical_facts_propose",
            toolset="memory",
            description=(
                "Propose an addition or removal to verified owner clinical facts "
                "(staged for explicit owner confirmation; blocked when context is tainted)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "allergies",
                            "chronic_conditions",
                            "medications",
                            "history",
                            "emergency_contacts",
                        ],
                    },
                    "value": {"type": "string"},
                    "action": {"type": "string", "enum": ["add", "remove"]},
                },
                "required": ["category", "value"],
            },
            handler=_handle_clinical_facts_propose,
            check_fn=_is_companion_mode,
        )
    )
    registry.register(
        ToolSpec(
            name="session_search",
            toolset="memory",
            description="Search past companion conversation history using SQLite FTS5.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_handle_session_search,
            check_fn=_is_companion_mode,
        )
    )
