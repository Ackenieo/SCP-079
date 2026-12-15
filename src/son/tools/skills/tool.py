"""Skill tools registration (skills_list, skill_view, skill_manage)."""

from __future__ import annotations

from typing import Any

from son.tools.registry import ToolRegistry, ToolSpec
from son.tools.skills.hub import LocalSkillHub


def register_skill_tools(registry: ToolRegistry) -> None:
    def _handle_list(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del args
        skills = ctx.get("skills")
        if skills is None:
            return {"success": False, "error": "SkillStore unavailable"}
        items = skills.list_skills()
        return {
            "success": True,
            "skills": [
                {"name": s.name, "description": s.description, "read_only": s.read_only}
                for s in items
            ],
        }

    def _handle_view(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        skills = ctx.get("skills")
        if skills is None:
            return {"success": False, "error": "SkillStore unavailable"}
        sk = skills.get_skill(args["name"])
        if sk is None:
            return {"success": False, "error": f"Skill not found: {args['name']}"}
        return {
            "success": True,
            "name": sk.name,
            "description": sk.description,
            "content": sk.content,
            "read_only": sk.read_only,
        }

    def _handle_manage(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        skills = ctx.get("skills")
        if skills is None:
            return {"success": False, "error": "SkillStore unavailable"}
        action = args["action"]
        if action == "upsert":
            hub = LocalSkillHub(skills)
            return hub.install(
                name=args["name"],
                description=args.get("description", ""),
                content=args.get("content", ""),
                source="agent_self_evolution",
            )
        if action == "archive":
            return skills.archive_skill(args["name"])
        return {"success": False, "error": f"Unknown skill_manage action: {action}"}

    registry.register(
        ToolSpec(
            name="skills_list",
            toolset="skills",
            description="List available workflow skills.",
            parameters={"type": "object", "properties": {}},
            handler=_handle_list,
        )
    )
    registry.register(
        ToolSpec(
            name="skill_view",
            toolset="skills",
            description="View a saved workflow skill by name.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=_handle_view,
        )
    )
    registry.register(
        ToolSpec(
            name="skill_manage",
            toolset="skills",
            description="Create, update (with AST & lint audit), or archive a reusable workflow skill.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["upsert", "archive"]},
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["action", "name"],
            },
            handler=_handle_manage,
            check_fn=lambda ctx: ctx.get("mode", "companion") == "companion",
        )
    )
