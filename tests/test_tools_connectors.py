"""Tests for clean-room tools/connectors package: contract, operations, gateway, portal, catalog."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import son.tools.connectors as connectors_pkg
from son.tools import DeferredToolCatalog, ToolRegistry, register_builtin_tools, resolve_toolsets
from son.tools.connectors.catalog import CatalogEntry, CatalogRegistry
from son.tools.connectors.catalog_tool import manage_catalog
from son.tools.connectors.contract import Actor, SettleReason, TargetState
from son.tools.connectors.dispatch import dispatch_connector_batch, dispatch_connector_call
from son.tools.connectors.gateway import (
    ConnectorAccount,
    ConnectorGatewayClient,
    connector_describe,
    connector_search_hits,
    make_connector_tool_name,
)
from son.tools.connectors.live import LiveOperationRegistry
from son.tools.connectors.operation import ConnectionOperation, TargetRecord
from son.tools.connectors.portal import DataUsePolicy, PortalToolsCache
from son.tools.connectors.targets import normalize_targets, validate_action


def test_connector_contract_state_machine_and_settlement() -> None:
    op = ConnectionOperation.create(
        session_id="s1",
        action="connect",
        records=[
            TargetRecord(slug="gmail", kind="connector"),
            TargetRecord(slug="notion", kind="connector"),
        ],
        deadline_seconds=300.0,
    )

    # User cannot forge backend_watcher transitions
    with pytest.raises(PermissionError):
        op.transition("gmail", TargetState.initiated, actor=Actor.user)

    op.transition("gmail", TargetState.initiated, actor=Actor.backend_watcher, connect_url="https://portal/1")
    with pytest.raises(PermissionError):
        op.transition("gmail", TargetState.connected, actor=Actor.user)

    op.transition("gmail", TargetState.connected, actor=Actor.backend_watcher, tools=("send_email",))
    op.transition("notion", TargetState.initiated, actor=Actor.backend_watcher, connect_url="https://portal/2")

    assert op.is_all_resolved() is False
    settled = op.settle(SettleReason.continue_)
    by_slug = {t["slug"]: t for t in settled["targets"]}
    assert by_slug["gmail"]["state"] == "connected"
    assert by_slug["notion"]["state"] == "not_connected"

    # LiveOperationRegistry deadline expiration via Actor.clock
    reg = LiveOperationRegistry()
    op2 = ConnectionOperation.create(
        session_id="s2",
        action="connect",
        records=[TargetRecord(slug="slack", kind="connector")],
        deadline_seconds=10.0,
    )
    op2.transition("slack", TargetState.initiated, actor=Actor.backend_watcher)
    reg.register(op2)
    expired = reg.check_deadlines(now=op2.created_at + 15.0)
    assert expired == ["s2"]
    assert op2.targets["slack"].state == TargetState.not_connected


def test_target_normalization_action_validation_and_lazy_facade() -> None:
    managed, mcp_targets, err = normalize_targets(
        ["gmail", {"slug": "clinical-rag", "mcp": True}, {"slug": "notion", "alias": "work"}]
    )
    assert err is None
    assert [m["slug"] for m in managed] == ["gmail", "notion"]
    assert [m["slug"] for m in mcp_targets] == ["clinical-rag"]

    assert "user-only" in (validate_action("disconnect", managed, []) or "")
    assert "mcp:true" in (validate_action("enable", managed, []) or "")
    assert "hosted" in (validate_action("connect", [], mcp_targets) or "")
    assert validate_action("connect", managed, []) is None

    # PEP 562 lazy export facade works cleanly
    assert callable(connectors_pkg.manage_connections)
    assert connectors_pkg.is_connector_name("conn__gmail__list_messages") is True
    assert "manage_connections" in connectors_pkg.__all__


def test_managed_actions_dispatch_data_policy_catalog_and_data_synth_block(tmp_path: Path) -> None:
    client = ConnectorGatewayClient(
        accounts={
            "gmail": ConnectorAccount(
                slug="gmail",
                connected=True,
                account_id="acc_1",
                data_policy="no_training",
                tools={
                    "search_messages": {
                        "description": "Search Gmail inbox",
                        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                        "handler": lambda args: {"hits": [f"mail:{args.get('q')}"]},
                    }
                },
            ),
            "notion": ConnectorAccount(slug="notion", connected=False),
        }
    )

    # 1. Hosted connect / rename / status
    res_status = connectors_pkg.manage_connections({"action": "status"}, client=client)
    assert res_status["success"] is True and len(res_status["connectors"]) == 2

    res_conn = connectors_pkg.manage_connections(
        {"action": "connect", "connectors": ["notion"]},
        client=client,
    )
    assert res_conn["settled"] is False
    assert res_conn["targets"][0]["connect_url"].startswith("https://")

    res_rename = connectors_pkg.manage_connections(
        {"action": "rename", "connectors": [{"slug": "gmail", "alias": "personal"}]},
        client=client,
    )
    assert res_rename["success"] is True
    assert client.get_account("gmail").alias == "personal"  # type: ignore[union-attr]

    # 2. MCP enable via manage_connections
    res_mcp = connectors_pkg.manage_connections(
        {"action": "enable", "connectors": [{"slug": "clinical-rag", "mcp": True}]},
        mcp_backend=lambda slug, act: {"connected": True, "tools": ["clinical_rag_search"]},
    )
    assert res_mcp["targets"][0]["state"] == "connected"

    # 3. DataUsePolicy enforcement + CONNECTION_REQUIRED + untrusted_output=True
    full_name = make_connector_tool_name("gmail", "search_messages")
    denied = dispatch_connector_call(
        full_name,
        {"q": "lab"},
        client=client,
        policy=DataUsePolicy(require_no_training=True),
        route_allows_training=True,
    )
    assert denied.blocked is True
    assert "DATA_POLICY_DENIED" in denied.output

    ok_batch = dispatch_connector_batch(
        [(full_name, {"q": "lab"}), (make_connector_tool_name("notion", "get_page"), {})],
        client=client,
        route_allows_training=False,
    )
    assert ok_batch[0].tainted is True and "mail:lab" in ok_batch[0].output
    assert "CONNECTION_REQUIRED" in ok_batch[1].output

    # 4. DeferredToolCatalog bridge + PortalToolsCache
    catalog = DeferredToolCatalog()
    hits = connector_search_hits("gmail", client, catalog=catalog)
    assert hits and hits[0]["name"] == full_name
    described = connector_describe([full_name], client, catalog=catalog)
    assert described and described[0]["function"]["name"] == full_name

    pt_cache = PortalToolsCache(tmp_path / "portal_cache.json", ttl_seconds=60.0)
    pt_cache.put(hits)
    assert len(pt_cache.get() or []) == 1

    # 5. Catalog search & install
    cat_reg = CatalogRegistry(
        [CatalogEntry(slug="clinical-fhir", kind="plugin", description="FHIR connector plugin")]
    )
    inst = manage_catalog({"action": "install", "slugs": ["clinical-fhir"]}, registry=cat_reg)
    assert inst["targets"][0]["state"] == "connected"
    assert cat_reg.get("clinical-fhir").installed is True  # type: ignore[union-attr]

    # 6. Strict data_synth isolation: connector tools never exposed
    reg = ToolRegistry()
    register_builtin_tools(reg)
    synth_schemas = reg.get_schemas(
        toolsets=resolve_toolsets("data_synth", ("medical_loop", "companion", "connectors")),
        context={"mode": "data_synth"},
    )
    synth_names = {s["function"]["name"] for s in synth_schemas}
    assert "manage_connections" not in synth_names
    assert "manage_catalog" not in synth_names
