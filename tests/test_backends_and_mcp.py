"""Tests for all 5 execution backends and native MCP client (in-process + stdio)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mcp_servers.clinical_rag.chunker import KnowledgeChunk
from mcp_servers.clinical_rag_server import ClinicalRAGIndex, build_clinical_rag_server
from son.backends import (
    BACKEND_REGISTRY,
    DaytonaBackend,
    DockerBackend,
    LocalBackend,
    ModalBackend,
    SSHBackend,
    create_backend,
)
from son.config import BackendsConfig, DockerBackendConfig, SSHBackendConfig
from son.tools import (
    InProcessMCPTransport,
    MCPClient,
    StdioMCPTransport,
    ToolRegistry,
    register_mcp_tools,
)


def test_five_backends_registry_and_execution(tmp_path: Path) -> None:
    assert set(BACKEND_REGISTRY) == {"local", "docker", "modal", "daytona", "ssh"}

    cfg = BackendsConfig(
        docker=DockerBackendConfig(image="python:3.11-slim", network_enabled=False, memory_limit="256m"),
        ssh=SSHBackendConfig(host="10.0.0.5", user="secops", port=2222),
    )

    local = create_backend("local", cfg)
    assert isinstance(local, LocalBackend)
    res = local.execute(f'"{sys.executable}" -c "print(42)"', cwd=tmp_path)
    assert res.exit_code == 0
    assert "42" in res.stdout

    docker = create_backend("docker", cfg)
    assert isinstance(docker, DockerBackend)
    d_cmd = docker.build_command("echo hi", cwd=tmp_path)
    assert d_cmd[:4] == ["docker", "run", "--rm", "--network"]
    assert "none" in d_cmd
    assert "256m" in d_cmd

    modal = create_backend("modal", cfg)
    assert isinstance(modal, ModalBackend)
    assert modal.build_command("pytest")[0] == "modal"

    daytona = create_backend("daytona", cfg)
    assert isinstance(daytona, DaytonaBackend)
    assert daytona.build_command("pytest")[0] == "daytona"

    ssh = create_backend("ssh", cfg)
    assert isinstance(ssh, SSHBackend)
    s_cmd = ssh.build_command("uname -a")
    assert "secops@10.0.0.5" in s_cmd
    assert "2222" in s_cmd


def test_mcp_client_inprocess_and_include_taint() -> None:
    chunks = [
        KnowledgeChunk(
            chunk_id="TEST-ACS-001",
            source="Test Cardiology Ref",
            section="Red Flags",
            specialty="cardiology",
            evidence_level="A",
            text="急性胸痛伴大汗淋漓与左肩放射痛需排查急性冠脉综合征。",
            red_flags=("大汗淋漓", "放射痛"),
        )
    ]
    rag_srv = build_clinical_rag_server(index=ClinicalRAGIndex(chunks))
    client = MCPClient(InProcessMCPTransport(rag_srv.handle_request))
    reg = ToolRegistry()

    with client:
        registered = register_mcp_tools(
            reg,
            "clinical-rag-mcp",
            client,
            include=["clinical_rag_search"],
        )
        assert registered == ["clinical_rag_search"]
        dispatch = reg.dispatch("clinical_rag_search", {"query": "急性胸痛 大汗"})
        assert dispatch.tainted is True
        data = json.loads(dispatch.output)
        assert len(data["results"]) >= 1
        assert data["results"][0]["chunk_id"] == "TEST-ACS-001"


def test_mcp_client_real_stdio_subprocess(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps(
            {
                "chunk_id": "TEST-PCN-001",
                "source": "Test Drug Label",
                "section": "Allergy",
                "specialty": "pharmacology",
                "evidence_level": "Label",
                "text": "Penicillin allergy contraindicates amoxicillin.",
                "red_flags": ["anaphylaxis"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    repo_root = str(Path(__file__).resolve().parents[1])
    transport = StdioMCPTransport(
        [sys.executable, "-m", "mcp_servers.clinical_rag_server", "--ingest", str(corpus_file)],
        env={"PYTHONPATH": f"{repo_root};{repo_root}\\src"},
        cwd=repo_root,
    )
    with MCPClient(transport) as client:
        tools = client.list_tools()
        assert [t.name for t in tools] == ["clinical_rag_search"]
        out = client.call_tool("clinical_rag_search", {"query": "penicillin allergy"})
        parsed = json.loads(out)
        assert any(r["chunk_id"] == "TEST-PCN-001" for r in parsed["results"])
