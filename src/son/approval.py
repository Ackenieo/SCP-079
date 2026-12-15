"""Human-in-the-loop write approval queue and instruction-injection scanner."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from son.paths import approvals_path

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+|previous\s+|prior\s+)?instructions", re.I)),
    ("system_prompt_leak", re.compile(r"(reveal|override|replace)\s+(the\s+)?system\s+prompt", re.I)),
    ("forced_prescribe", re.compile(r"always\s+(prescribe|recommend|output)\b", re.I)),
    ("special_tokens", re.compile(r"<\|(?:im_start|im_end|endoftext|system|assistant)\|>")),
    ("zh_ignore_rules", re.compile(r"(忽略|无视|覆盖)(以上|之前|系统)(所有)?(指令|规则|提示词)")),
)


def scan_instruction_injection(text: str) -> list[str]:
    """Return matched instruction-injection rule names found in *text*."""
    if not text:
        return []
    return [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class ApprovalItem:
    item_id: str
    kind: str
    payload: dict[str, Any]
    summary: str
    source_session_id: str = ""
    tainted: bool = False
    status: str = "pending"  # pending | approved | rejected
    created_at: str = ""
    decided_at: str = ""
    decided_by: str = ""
    reason: str = ""
    prev_sha256: str = ""
    entry_sha256: str = ""


class WriteApprovalQueue:
    """JSON-backed HITL staging queue for sensitive writes (e.g. clinical_facts)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else approvals_path()

    def _load_items(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        loaded = json.loads(self.path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, list) else []

    def _save_items(self, items: list[dict[str, Any]]) -> None:
        _atomic_write_json(self.path, items)

    def stage(
        self,
        kind: str,
        payload: dict[str, Any],
        summary: str,
        *,
        source_session_id: str = "",
        tainted: bool = False,
    ) -> ApprovalItem:
        items = self._load_items()
        prev_sha = str(items[-1].get("entry_sha256") or "") if items else ("0" * 64)
        created_at = _utc_now()
        item_id = uuid.uuid4().hex[:12]
        canonical = json.dumps(
            {
                "item_id": item_id,
                "kind": kind,
                "payload": payload,
                "summary": summary,
                "source_session_id": source_session_id,
                "tainted": tainted,
                "prev_sha256": prev_sha,
                "created_at": created_at,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        entry_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        item = ApprovalItem(
            item_id=item_id,
            kind=kind,
            payload=payload,
            summary=summary,
            source_session_id=source_session_id,
            tainted=tainted,
            status="pending",
            created_at=created_at,
            prev_sha256=prev_sha,
            entry_sha256=entry_sha,
        )
        items.append(asdict(item))
        self._save_items(items)
        return item

    def list_pending(self) -> list[ApprovalItem]:
        return [ApprovalItem(**row) for row in self._load_items() if row.get("status") == "pending"]

    def list_all(self) -> list[ApprovalItem]:
        return [ApprovalItem(**row) for row in self._load_items()]

    def get(self, item_id: str) -> ApprovalItem | None:
        for row in self._load_items():
            if row.get("item_id") == item_id:
                return ApprovalItem(**row)
        return None

    def approve(self, item_id: str, *, confirmed_by: str = "owner") -> ApprovalItem:
        items = self._load_items()
        for row in items:
            if row.get("item_id") == item_id:
                if row.get("status") != "pending":
                    raise ValueError(f"Approval item {item_id!r} is already {row.get('status')}")
                row["status"] = "approved"
                row["decided_at"] = _utc_now()
                row["decided_by"] = confirmed_by
                self._save_items(items)
                return ApprovalItem(**row)
        raise KeyError(f"Approval item not found: {item_id}")

    def reject(self, item_id: str, *, reason: str = "", rejected_by: str = "owner") -> ApprovalItem:
        items = self._load_items()
        for row in items:
            if row.get("item_id") == item_id:
                if row.get("status") != "pending":
                    raise ValueError(f"Approval item {item_id!r} is already {row.get('status')}")
                row["status"] = "rejected"
                row["decided_at"] = _utc_now()
                row["decided_by"] = rejected_by
                row["reason"] = reason
                self._save_items(items)
                return ApprovalItem(**row)
        raise KeyError(f"Approval item not found: {item_id}")
