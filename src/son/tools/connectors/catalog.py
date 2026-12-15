"""Plugin/skill catalog registry for manage_catalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CatalogKind = Literal["plugin", "skill"]


@dataclass
class CatalogEntry:
    slug: str
    kind: CatalogKind
    description: str
    version: str = "0.1.0"
    installed: bool = False
    enabled: bool = False


class CatalogRegistry:
    """In-memory / extensible catalog of installable plugins and skills."""

    def __init__(self, entries: list[CatalogEntry] | None = None) -> None:
        self._entries: dict[str, CatalogEntry] = {
            e.slug: e for e in (entries or [])
        }

    def add(self, entry: CatalogEntry) -> None:
        self._entries[entry.slug] = entry

    def get(self, slug: str) -> CatalogEntry | None:
        return self._entries.get(slug)

    def search(self, query: str = "", *, kind: CatalogKind | None = None) -> list[CatalogEntry]:
        q = query.strip().lower()
        out: list[CatalogEntry] = []
        for entry in self._entries.values():
            if kind is not None and entry.kind != kind:
                continue
            if not q or q in entry.slug.lower() or q in entry.description.lower():
                out.append(entry)
        return out
