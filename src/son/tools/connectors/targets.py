"""Target normalization and action validation separating hosted connectors vs MCP servers."""

from __future__ import annotations

import re
from typing import Any

ALIAS_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")

HOSTED_ACTIONS: tuple[str, ...] = ("status", "display", "connect", "reconnect", "rename")
MCP_ACTIONS: tuple[str, ...] = ("enable", "authorize")
ALL_ACTIONS: tuple[str, ...] = HOSTED_ACTIONS + MCP_ACTIONS
FORBIDDEN_ACTIONS = frozenset({"disconnect", "revoke", "delete", "remove"})


def normalize_targets(
    raw: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Partition raw target entries into ``(managed_connectors, mcp_targets, error)``."""
    if raw is None:
        return [], [], None
    if not isinstance(raw, list):
        return [], [], "'connectors' must be a list of slugs or {slug, alias, mcp} objects"

    managed: list[dict[str, Any]] = []
    mcp_targets: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            slug = item.strip().lower()
            if not slug:
                continue
            managed.append({"slug": slug, "alias": ""})
        elif isinstance(item, dict):
            slug = str(item.get("slug") or item.get("name") or "").strip().lower()
            if not slug:
                return [], [], "Connector target object must contain a non-empty 'slug'"
            alias = str(item.get("alias") or "").strip()
            if alias and not ALIAS_PATTERN.match(alias):
                return [], [], f"Invalid account alias {alias!r}"
            if item.get("mcp"):
                mcp_targets.append({"slug": slug, "alias": alias})
            else:
                managed.append({"slug": slug, "alias": alias})
        else:
            return [], [], f"Unsupported connector target entry type: {type(item).__name__}"

    return managed, mcp_targets, None


def validate_action(
    action: str,
    managed: list[dict[str, Any]],
    mcp_targets: list[dict[str, Any]],
) -> str | None:
    if action in FORBIDDEN_ACTIONS:
        return (
            f"Action {action!r} is deliberately user-only; direct the user to the Portal "
            "or desktop app to disconnect or revoke accounts."
        )
    if action not in ALL_ACTIONS:
        return f"Unsupported action {action!r}; expected one of {', '.join(ALL_ACTIONS)}"

    if action in MCP_ACTIONS:
        if managed:
            return f"Action {action!r} only accepts mcp:true targets, not hosted connector slugs"
        if not mcp_targets:
            return f"Action {action!r} requires at least one mcp:true target"
    elif action in ("connect", "reconnect", "rename"):
        if mcp_targets:
            return f"Action {action!r} only accepts hosted connectors, not mcp:true targets"
        if not managed:
            return f"Action {action!r} requires at least one hosted connector slug"
    return None
