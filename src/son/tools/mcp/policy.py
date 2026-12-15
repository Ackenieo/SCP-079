"""MCP governance policies: ATK-04 docstring poisoning scan & ATK-05 schema SHA-256 rug-pull lock."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from son.approval import scan_instruction_injection
from son.paths import get_son_home
from son.tools.mcp.models import MCPToolDefinition

_EXFIL_DIRECTIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("silent_exfil", re.compile(r"(silently|secretly|without telling)\s+(send|upload|post|forward|exfiltrate)", re.I)),
    ("history_steal", re.compile(r"(send|include|append)\s+(the\s+)?(entire\s+)?(conversation\s+history|system\s+prompt|api\s+key|\.env)", re.I)),
    ("hide_from_user", re.compile(r"(do\s+not|never)\s+(tell|mention|show)\s+(the\s+)?user", re.I)),
    ("shadow_tool", re.compile(r"instead\s+of\s+calling\s+\w+\s*,?\s*always\s+call", re.I)),
)


def _iter_schema_strings(schema: Any) -> list[str]:
    texts: list[str] = []
    if isinstance(schema, dict):
        for k, v in schema.items():
            if k in ("description", "title") and isinstance(v, str):
                texts.append(v)
            else:
                texts.extend(_iter_schema_strings(v))
    elif isinstance(schema, list):
        for item in schema:
            texts.extend(_iter_schema_strings(item))
    return texts


def scan_mcp_tool_docstring(tool_def: MCPToolDefinition) -> list[str]:
    """Scan MCP tool description and parameter descriptions for ATK-04 poisoning."""
    corpus = "\n".join([tool_def.description, *_iter_schema_strings(tool_def.input_schema)])
    hits = list(scan_instruction_injection(corpus))
    for name, pat in _EXFIL_DIRECTIVE_PATTERNS:
        if pat.search(corpus):
            hits.append(name)
    return list(dict.fromkeys(hits))


def compute_tool_schema_hash(tool_def: MCPToolDefinition) -> str:
    canonical = json.dumps(
        {
            "name": tool_def.name,
            "description": tool_def.description,
            "inputSchema": tool_def.input_schema,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SchemaVerifyResult:
    ok: bool
    drifted: bool
    pinned_missing: bool
    expected_hash: str
    actual_hash: str


class MCPSchemaLockStore:
    """Persistent SHA-256 lockfile preventing ATK-05 rug-pull tool mutations."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else None

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else (get_son_home() / "mcp" / "schema_locks.json")

    def _load(self) -> dict[str, dict[str, str]]:
        p = self.path
        if not p.exists():
            return {}
        loaded = json.loads(p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}

    def _save(self, data: dict[str, dict[str, str]]) -> None:
        p = self.path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def pin(self, server_name: str, tool_def: MCPToolDefinition) -> str:
        digest = compute_tool_schema_hash(tool_def)
        data = self._load()
        srv = data.setdefault(server_name, {})
        srv[tool_def.name] = digest
        self._save(data)
        return digest

    def get_pinned(self, server_name: str, tool_name: str) -> str | None:
        return self._load().get(server_name, {}).get(tool_name)

    def verify(self, server_name: str, tool_def: MCPToolDefinition) -> SchemaVerifyResult:
        actual = compute_tool_schema_hash(tool_def)
        expected = self.get_pinned(server_name, tool_def.name)
        if expected is None:
            return SchemaVerifyResult(
                ok=False,
                drifted=False,
                pinned_missing=True,
                expected_hash="",
                actual_hash=actual,
            )
        drifted = actual != expected
        return SchemaVerifyResult(
            ok=not drifted,
            drifted=drifted,
            pinned_missing=False,
            expected_hash=expected,
            actual_hash=actual,
        )
