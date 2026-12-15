"""Browser automation tool registration (always marked untrusted_output=True)."""

from __future__ import annotations

from typing import Any

from son.browser.cdp import BrowserSessionManager
from son.tools.registry import ToolRegistry, ToolSpec


def register_browser_tools(
    registry: ToolRegistry,
    manager: BrowserSessionManager | None = None,
) -> None:
    mgr = manager or BrowserSessionManager()

    def _handle_browser(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        return mgr.execute_action(
            action=args["action"],
            url=args.get("url", ""),
            selector=args.get("selector", ""),
            text=args.get("text", ""),
        )

    registry.register(
        ToolSpec(
            name="browser_action",
            toolset="companion",
            description="Drive Chromium/Camofox via CDP (list_targets, navigate, snapshot, click, extract).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list_targets", "navigate", "snapshot", "click", "extract"],
                    },
                    "url": {"type": "string"},
                    "selector": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["action"],
            },
            handler=_handle_browser,
            check_fn=lambda ctx: ctx.get("mode", "companion") == "companion",
            untrusted_output=True,
        )
    )
