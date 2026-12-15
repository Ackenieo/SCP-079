"""Connector gateway availability and guest identity configuration."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class ConnectorGatewayConfig:
    base_url: str = ""
    api_key_env: str = "SON_GATEWAY_TOKEN"
    timeout_seconds: float = 20.0

    def resolve_token(self) -> str:
        return os.environ.get(self.api_key_env, "")


def connectors_available(config: ConnectorGatewayConfig | None = None) -> bool:
    if config is not None and config.base_url.strip():
        return True
    return bool(os.environ.get("SON_CONNECTOR_GATEWAY_URL", "").strip())


def ensure_guest_identity(existing: str = "") -> str:
    return existing.strip() or f"guest_{uuid.uuid4().hex[:12]}"


def guest_identity_pending(identity: str) -> bool:
    return identity.startswith("guest_")
