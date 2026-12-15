"""Connector integration boundary with PEP 562 lazy exports."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, str] = {
    "CONNECTOR_BATCH_SENTINEL": "son.tools.connectors.gateway.names",
    "MANAGE_CATALOG_SCHEMA": "son.tools.connectors.catalog_tool",
    "MANAGE_CONNECTIONS_SCHEMA": "son.tools.connectors.tool",
    "connector_describe": "son.tools.connectors.gateway.bridge",
    "connector_search_hits": "son.tools.connectors.gateway.bridge",
    "connectors_available": "son.tools.connectors.gateway.config",
    "dispatch_connector_batch": "son.tools.connectors.dispatch",
    "dispatch_connector_call": "son.tools.connectors.dispatch",
    "ensure_guest_identity": "son.tools.connectors.gateway.config",
    "guest_identity_pending": "son.tools.connectors.gateway.config",
    "is_connector_name": "son.tools.connectors.gateway.names",
    "manage_catalog": "son.tools.connectors.catalog_tool",
    "manage_connections": "son.tools.connectors.tool",
    "register_connector_tools": "son.tools.connectors.tool",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
