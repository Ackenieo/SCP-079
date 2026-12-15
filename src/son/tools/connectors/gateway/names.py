"""Connector tool naming helpers and batch sentinel."""

from __future__ import annotations

CONNECTOR_BATCH_SENTINEL = "__connector_batch__"
_PREFIX = "conn__"


def make_connector_tool_name(slug: str, tool_name: str) -> str:
    return f"{_PREFIX}{slug.strip().lower()}__{tool_name.strip()}"


def is_connector_name(name: str) -> bool:
    return name.startswith(_PREFIX) and "__" in name[len(_PREFIX) :]


def parse_connector_name(name: str) -> tuple[str, str]:
    if not is_connector_name(name):
        raise ValueError(f"Not a connector tool name: {name!r}")
    rest = name[len(_PREFIX) :]
    slug, tool_name = rest.split("__", 1)
    return slug, tool_name
