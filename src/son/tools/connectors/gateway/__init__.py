"""Connector gateway client subpackage."""

from son.tools.connectors.gateway.bridge import connector_describe, connector_search_hits
from son.tools.connectors.gateway.client import ConnectorAccount, ConnectorGatewayClient
from son.tools.connectors.gateway.config import (
    ConnectorGatewayConfig,
    connectors_available,
    ensure_guest_identity,
    guest_identity_pending,
)
from son.tools.connectors.gateway.names import (
    CONNECTOR_BATCH_SENTINEL,
    is_connector_name,
    make_connector_tool_name,
    parse_connector_name,
)

__all__ = [
    "CONNECTOR_BATCH_SENTINEL",
    "is_connector_name",
    "make_connector_tool_name",
    "parse_connector_name",
    "ConnectorGatewayConfig",
    "connectors_available",
    "ensure_guest_identity",
    "guest_identity_pending",
    "ConnectorAccount",
    "ConnectorGatewayClient",
    "connector_search_hits",
    "connector_describe",
]
