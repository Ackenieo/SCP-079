"""Cron management tool (disabled in data_synth mode)."""

from __future__ import annotations

from typing import Any

from son.cron.scheduler import CronJobStore
from son.tools.registry import ToolRegistry, ToolSpec


def register_cron_tools(
    registry: ToolRegistry,
    store: CronJobStore | None = None,
) -> None:
    def _handle_cron(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        active_store = store or CronJobStore()
        action = args["action"]
        if action == "list":
            return {"success": True, "jobs": [j.to_dict() for j in active_store.list_jobs()]}
        if action == "add":
            job = active_store.add_job(
                name=args["name"],
                schedule=args["schedule"],
                prompt=args["prompt"],
                target_platform=args.get("target_platform", ""),
                target_chat_id=args.get("target_chat_id", ""),
            )
            return {"success": True, "job": job.to_dict()}
        if action == "remove":
            ok = active_store.remove_job(args["job_id"])
            return {"success": ok, "job_id": args["job_id"]}
        return {"success": False, "error": f"Unknown cron action: {action}"}

    registry.register(
        ToolSpec(
            name="cron_manage",
            toolset="companion",
            description="Create, list, or remove recurring reminder cron jobs (companion mode only).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "add", "remove"]},
                    "name": {"type": "string"},
                    "schedule": {"type": "string"},
                    "prompt": {"type": "string"},
                    "job_id": {"type": "string"},
                    "target_platform": {"type": "string"},
                    "target_chat_id": {"type": "string"},
                },
                "required": ["action"],
            },
            handler=_handle_cron,
            check_fn=lambda ctx: ctx.get("mode", "companion") == "companion",
        )
    )
