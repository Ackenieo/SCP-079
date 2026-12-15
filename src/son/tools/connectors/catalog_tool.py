"""Catalog lifecycle tool (search, status, install, enable) backed by ConnectionOperation."""

from __future__ import annotations

from typing import Any

from son.tools.connectors.catalog import CatalogRegistry
from son.tools.connectors.contract import Actor, SettleReason, TargetState
from son.tools.connectors.operation import ConnectionOperation, TargetRecord


def manage_catalog(
    args: dict[str, Any],
    *,
    registry: CatalogRegistry | None = None,
    session_id: str = "default",
) -> dict[str, Any]:
    cat = registry or CatalogRegistry()
    action = str(args.get("action") or "status").strip().lower()

    if action == "search":
        hits = cat.search(str(args.get("query") or ""), kind=args.get("kind"))
        return {
            "success": True,
            "action": "search",
            "results": [
                {
                    "slug": e.slug,
                    "kind": e.kind,
                    "description": e.description,
                    "version": e.version,
                    "installed": e.installed,
                    "enabled": e.enabled,
                }
                for e in hits
            ],
        }

    if action == "status":
        entries = cat.search("")
        return {
            "success": True,
            "action": "status",
            "entries": [
                {"slug": e.slug, "kind": e.kind, "installed": e.installed, "enabled": e.enabled}
                for e in entries
            ],
        }

    if action in ("install", "enable"):
        slugs = [str(s).strip() for s in (args.get("slugs") or ()) if str(s).strip()]
        if not slugs:
            return {"success": False, "error": f"Action {action!r} requires non-empty 'slugs'"}
        records: list[TargetRecord] = []
        missing: list[str] = []
        for slug in slugs:
            entry = cat.get(slug)
            if entry is None:
                missing.append(slug)
            else:
                records.append(TargetRecord(slug=slug, kind=entry.kind))
        if missing and not records:
            return {"success": False, "error": f"Unknown catalog slug(s): {', '.join(missing)}"}

        op = ConnectionOperation.create(session_id=session_id, action=action, records=records)
        for rec in records:
            entry = cat.get(rec.slug)
            assert entry is not None
            op.transition(rec.slug, TargetState.initiated, actor=Actor.backend_watcher)
            if action == "install":
                entry.installed = True
                entry.enabled = True
            else:
                if not entry.installed:
                    op.transition(
                        rec.slug,
                        TargetState.failed,
                        actor=Actor.backend_watcher,
                        reason="Not installed yet",
                    )
                    continue
                entry.enabled = True
            op.transition(rec.slug, TargetState.connected, actor=Actor.backend_watcher)
        return {"success": True, "missing": missing, **op.settle(SettleReason.all_resolved)}

    return {"success": False, "error": f"Unsupported manage_catalog action: {action}"}


MANAGE_CATALOG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["search", "status", "install", "enable"]},
        "query": {"type": "string"},
        "kind": {"type": "string", "enum": ["plugin", "skill"]},
        "slugs": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action"],
}
