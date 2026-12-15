"""Deferred tool catalog for on-demand discovery (tool_search / tool_describe)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from son.tools.arg_coercion import sanitize_tool_schema
from son.tools.registry import ToolRegistry, ToolSpec

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


@dataclass(frozen=True)
class DeferredToolEntry:
    name: str
    source: str
    description: str
    parameters: dict[str, Any]
    toolset: str = "deferred"
    tags: tuple[str, ...] = ()
    handler: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None
    untrusted_output: bool = True

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": sanitize_tool_schema(self.parameters),
            },
        }


class DeferredToolCatalog:
    """Stores cold/connector tools out-of-band until discovered via tool_search/tool_describe."""

    def __init__(self) -> None:
        self._entries: dict[str, DeferredToolEntry] = {}
        self._unlocked: set[str] = set()

    def register(self, entry: DeferredToolEntry) -> None:
        self._entries[entry.name] = entry

    def get(self, name: str) -> DeferredToolEntry | None:
        return self._entries.get(name)

    def list_entries(self) -> list[DeferredToolEntry]:
        return list(self._entries.values())

    def unlocked_names(self) -> set[str]:
        return set(self._unlocked)

    def search(self, query: str, *, limit: int = 8) -> list[dict[str, Any]]:
        q_tokens = {t.lower() for t in _TOKEN_RE.findall(query)}
        if not q_tokens:
            items = list(self._entries.values())[:limit]
            return [
                {"name": e.name, "source": e.source, "description": e.description, "score": 1.0}
                for e in items
            ]

        scored: list[tuple[float, DeferredToolEntry]] = []
        for entry in self._entries.values():
            hay = f"{entry.name} {entry.source} {entry.description} {' '.join(entry.tags)}".lower()
            h_tokens = set(_TOKEN_RE.findall(hay))
            overlap = len(q_tokens & h_tokens)
            substr_bonus = sum(1.5 for qt in q_tokens if qt in entry.name.lower())
            score = overlap + substr_bonus
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "name": e.name,
                "source": e.source,
                "description": e.description,
                "score": round(s, 3),
            }
            for s, e in scored[:limit]
        ]

    def describe(
        self,
        names: list[str],
        *,
        unlock: bool = True,
        registry: ToolRegistry | None = None,
    ) -> dict[str, Any]:
        found: list[dict[str, Any]] = []
        missing: list[str] = []
        for name in names:
            entry = self._entries.get(name)
            if entry is None:
                missing.append(name)
                continue
            if unlock:
                self._unlocked.add(name)
                if registry is not None and entry.handler is not None and registry.get(name) is None:
                    registry.register(
                        ToolSpec(
                            name=entry.name,
                            toolset=entry.toolset,
                            description=entry.description,
                            parameters=entry.parameters,
                            handler=entry.handler,
                            untrusted_output=entry.untrusted_output,
                        )
                    )
            found.append(entry.to_openai_schema())
        return {"tools": found, "missing": missing, "unlocked": sorted(self._unlocked)}


def register_deferral_tools(
    registry: ToolRegistry,
    catalog: DeferredToolCatalog | None = None,
) -> DeferredToolCatalog:
    active_catalog = catalog or DeferredToolCatalog()

    def _handle_search(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        cat = ctx.get("deferred_catalog") or active_catalog
        hits = cat.search(str(args["query"]), limit=int(args.get("limit", 8)))
        return {"success": True, "matches": hits}

    def _handle_describe(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        cat = ctx.get("deferred_catalog") or active_catalog
        names = [str(n) for n in (args.get("names") or ())]
        res = cat.describe(names, unlock=True, registry=registry)
        return {"success": True, **res}

    registry.register(
        ToolSpec(
            name="tool_search",
            toolset="deferral",
            description="Search deferred/connector tools by keyword without bloating the active tool list.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_handle_search,
        )
    )
    registry.register(
        ToolSpec(
            name="tool_describe",
            toolset="deferral",
            description="Fetch full parameter schemas for deferred tool names and unlock them for invocation.",
            parameters={
                "type": "object",
                "properties": {
                    "names": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["names"],
            },
            handler=_handle_describe,
        )
    )
    return active_catalog
