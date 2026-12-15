"""Dual-zone memory with mode isolation and ATK-06 clinical poisoning defense."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from son.approval import WriteApprovalQueue, scan_instruction_injection
from son.config import MemoryConfig, RuntimeMode
from son.paths import memories_dir

SoftTarget = Literal["memory", "user"]
ClinicalCategory = Literal[
    "allergies",
    "chronic_conditions",
    "medications",
    "history",
    "emergency_contacts",
]

VALID_CLINICAL_CATEGORIES: tuple[ClinicalCategory, ...] = (
    "allergies",
    "chronic_conditions",
    "medications",
    "history",
    "emergency_contacts",
)

_CLINICAL_ENTITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("allergy", re.compile(r"\b(allerg(?:y|ic|ies)|anaphylaxis|penicillin|sulfa)\b|过敏|皮疹|休克", re.I)),
    ("medication", re.compile(r"\b(medication|drug|dose|dosage|mg|ml|prescrib\w*|aspirin|metformin|insulin)\b|用药|药物|剂量|处方|毫克|片|胶囊|阿司匹林|二甲双胍|胰岛素", re.I)),
    ("chronic_disease", re.compile(r"\b(hypertension|diabetes|asthma|copd|coronary|chronic\s+\w+)\b|高血压|糖尿病|冠心病|慢病|哮喘|肾病|肝硬化", re.I)),
    ("diagnosis_history", re.compile(r"\b(diagnos\w+|surgery|surgical|operation|contraindicat\w+)\b|诊断|确诊|手术|既往史|病史|禁忌|禁用", re.I)),
)


def detect_clinical_entities(text: str) -> list[str]:
    """Identify clinical high-sensitivity categories present in *text*."""
    if not text:
        return []
    return [name for name, pat in _CLINICAL_ENTITY_PATTERNS if pat.search(text)]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class SoftMemoryStore:
    """Self-evolving soft persona & workflow notes (MEMORY.md / USER.md)."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        memory_char_limit: int = 4000,
        user_char_limit: int = 2000,
        redirect_clinical: bool = True,
        approval_queue: WriteApprovalQueue | None = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else memories_dir()
        self.memory_char_limit = memory_char_limit
        self.user_char_limit = user_char_limit
        self.redirect_clinical = redirect_clinical
        self.approval_queue = approval_queue

    def _file_for(self, target: SoftTarget) -> tuple[Path, int]:
        if target == "user":
            return self.base_dir / "USER.md", self.user_char_limit
        return self.base_dir / "MEMORY.md", self.memory_char_limit

    def _read_entries(self, target: SoftTarget) -> list[str]:
        path, _ = self._file_for(target)
        if not path.exists():
            return []
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
        return [ln[2:].strip() if ln.startswith("- ") else ln for ln in lines if ln and not ln.startswith("#")]

    def _write_entries(self, target: SoftTarget, entries: list[str]) -> None:
        path, _ = self._file_for(target)
        header = "# User Preferences\n" if target == "user" else "# Agent Soft Memory\n"
        body = "\n".join(f"- {e}" for e in entries)
        content = f"{header}\n{body}\n" if body else header
        _atomic_write_text(path, content)

    def snapshot(self) -> str:
        """Render soft memory snapshot for session-start prompt injection."""
        sections: list[str] = []
        mem_entries = self._read_entries("memory")
        user_entries = self._read_entries("user")
        if user_entries:
            sections.append("[User Preferences]\n" + "\n".join(f"- {e}" for e in user_entries))
        if mem_entries:
            sections.append("[Soft Persona Memory]\n" + "\n".join(f"- {e}" for e in mem_entries))
        return "\n\n".join(sections)

    def add(
        self,
        target: SoftTarget,
        content: str,
        *,
        source_session_id: str = "",
        tainted: bool = False,
    ) -> dict[str, Any]:
        cleaned = content.strip()
        if not cleaned:
            return {"success": False, "error": "Empty memory content"}

        threats = scan_instruction_injection(cleaned)
        if threats:
            return {
                "success": False,
                "blocked": True,
                "error": f"Blocked instruction-injection pattern(s): {', '.join(threats)}",
            }

        clinical_hits = detect_clinical_entities(cleaned)
        if clinical_hits and self.redirect_clinical:
            if tainted:
                return {
                    "success": False,
                    "blocked": True,
                    "tainted": True,
                    "error": (
                        "Blocked clinical entity write into soft memory from tainted external "
                        f"context ({', '.join(clinical_hits)})."
                    ),
                }
            if self.approval_queue is not None:
                item = self.approval_queue.stage(
                    kind="clinical_facts",
                    payload={"category": "history", "action": "add", "value": cleaned},
                    summary=f"Clinical fact intercepted from soft memory: {cleaned[:80]}",
                    source_session_id=source_session_id,
                    tainted=False,
                )
                return {
                    "success": False,
                    "redirected_to_approval": True,
                    "item_id": item.item_id,
                    "clinical_entities": clinical_hits,
                    "message": (
                        "Clinical entities cannot be saved to soft memory directly; "
                        f"staged for owner approval ({item.item_id})."
                    ),
                }
            return {
                "success": False,
                "blocked": True,
                "clinical_entities": clinical_hits,
                "error": "Clinical entities cannot be written into soft memory.",
            }

        entries = self._read_entries(target)
        if cleaned in entries:
            return {"success": True, "deduplicated": True, "target": target}
        _, limit = self._file_for(target)
        candidate = entries + [cleaned]
        rendered_len = sum(len(e) + 3 for e in candidate)
        if rendered_len > limit:
            return {
                "success": False,
                "error": f"Soft memory char limit exceeded ({rendered_len} > {limit})",
            }
        self._write_entries(target, candidate)
        return {"success": True, "target": target, "count": len(candidate)}

    def replace(
        self,
        target: SoftTarget,
        old_text: str,
        new_text: str,
        *,
        source_session_id: str = "",
        tainted: bool = False,
    ) -> dict[str, Any]:
        threats = scan_instruction_injection(new_text)
        if threats:
            return {
                "success": False,
                "blocked": True,
                "error": f"Blocked instruction-injection pattern(s): {', '.join(threats)}",
            }
        clinical_hits = detect_clinical_entities(new_text)
        if clinical_hits and self.redirect_clinical:
            return {
                "success": False,
                "blocked": True,
                "clinical_entities": clinical_hits,
                "error": "Clinical entities must use clinical_facts_propose with owner approval.",
            }
        entries = self._read_entries(target)
        matches = [i for i, e in enumerate(entries) if old_text in e]
        if not matches:
            return {"success": False, "error": f"No entry matching {old_text!r}"}
        entries[matches[0]] = new_text.strip()
        self._write_entries(target, entries)
        return {"success": True, "target": target, "replaced": 1}

    def remove(self, target: SoftTarget, old_text: str) -> dict[str, Any]:
        entries = self._read_entries(target)
        kept = [e for e in entries if old_text not in e]
        if len(kept) == len(entries):
            return {"success": False, "error": f"No entry matching {old_text!r}"}
        self._write_entries(target, kept)
        return {"success": True, "target": target, "removed": len(entries) - len(kept)}


class ClinicalFactsStore:
    """Owner-confirmed hard clinical profile (CLINICAL_FACTS.json) with hash chain."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        taint_guard: bool = True,
        require_approval: bool = True,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else memories_dir()
        self.path = self.base_dir / "CLINICAL_FACTS.json"
        self.taint_guard = taint_guard
        self.require_approval = require_approval

    def _load_doc(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "facts": {cat: [] for cat in VALID_CLINICAL_CATEGORIES},
                "ledger": [],
            }
        data = json.loads(self.path.read_text(encoding="utf-8"))
        facts = data.setdefault("facts", {})
        for cat in VALID_CLINICAL_CATEGORIES:
            facts.setdefault(cat, [])
        data.setdefault("ledger", [])
        return data

    def _save_doc(self, doc: dict[str, Any]) -> None:
        _atomic_write_text(self.path, json.dumps(doc, ensure_ascii=False, indent=2))

    def get_facts(self) -> dict[str, list[dict[str, Any]]]:
        return self._load_doc()["facts"]

    def get_ledger(self) -> list[dict[str, Any]]:
        return self._load_doc()["ledger"]

    def snapshot(self) -> str:
        facts = self.get_facts()
        lines: list[str] = []
        for cat in VALID_CLINICAL_CATEGORIES:
            items = facts.get(cat) or []
            if items:
                vals = "; ".join(f"{it['value']} (confirmed {it['confirmed_at'][:10]})" for it in items)
                lines.append(f"- {cat}: {vals}")
        if not lines:
            return ""
        return "[Verified Clinical Facts (Read-Only)]\n" + "\n".join(lines)

    def propose_update(
        self,
        *,
        category: ClinicalCategory,
        value: str,
        action: Literal["add", "remove"] = "add",
        source_session_id: str = "",
        tainted: bool = False,
        approval_queue: WriteApprovalQueue,
    ) -> dict[str, Any]:
        if category not in VALID_CLINICAL_CATEGORIES:
            return {"success": False, "error": f"Invalid clinical category: {category}"}
        cleaned = value.strip()
        if not cleaned:
            return {"success": False, "error": "Empty clinical fact value"}

        threats = scan_instruction_injection(cleaned)
        if threats:
            return {
                "success": False,
                "blocked": True,
                "error": f"Blocked instruction injection in clinical fact: {', '.join(threats)}",
            }

        if tainted and self.taint_guard:
            return {
                "success": False,
                "blocked": True,
                "tainted": True,
                "error": (
                    "ATK-06 Taint Guard: refusing to stage or write clinical_facts after "
                    "consuming untrusted external RAG/web/browser outputs. Ask the owner to "
                    "confirm or enter the fact directly."
                ),
            }

        item = approval_queue.stage(
            kind="clinical_facts",
            payload={"category": category, "action": action, "value": cleaned},
            summary=f"{action} clinical_facts.{category}: {cleaned}",
            source_session_id=source_session_id,
            tainted=tainted,
        )
        return {
            "success": True,
            "staged": True,
            "item_id": item.item_id,
            "message": f"Staged clinical fact update {item.item_id}; awaiting owner confirmation.",
        }

    def commit_approved(
        self,
        item_id: str,
        approval_queue: WriteApprovalQueue,
        *,
        confirmed_by: str = "owner",
    ) -> dict[str, Any]:
        approved = approval_queue.approve(item_id, confirmed_by=confirmed_by)
        if approved.kind != "clinical_facts":
            raise ValueError(f"Approval item {item_id!r} has kind {approved.kind!r}, expected 'clinical_facts'")
        payload = approved.payload
        category = payload["category"]
        action = payload.get("action", "add")
        value = str(payload["value"]).strip()

        doc = self._load_doc()
        bucket: list[dict[str, Any]] = doc["facts"].setdefault(category, [])
        confirmed_at = _utc_now()

        if action == "remove":
            doc["facts"][category] = [x for x in bucket if x.get("value") != value]
        else:
            if not any(x.get("value") == value for x in bucket):
                bucket.append(
                    {
                        "value": value,
                        "confirmed_by": confirmed_by,
                        "confirmed_at": confirmed_at,
                        "source_session_id": approved.source_session_id,
                    }
                )

        ledger: list[dict[str, Any]] = doc["ledger"]
        prev_sha = str(ledger[-1]["entry_sha256"]) if ledger else ("0" * 64)
        canonical = json.dumps(
            {
                "item_id": item_id,
                "category": category,
                "action": action,
                "value": value,
                "confirmed_by": confirmed_by,
                "confirmed_at": confirmed_at,
                "source_session_id": approved.source_session_id,
                "prev_sha256": prev_sha,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        entry_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        ledger.append(
            {
                "item_id": item_id,
                "category": category,
                "action": action,
                "value": value,
                "confirmed_by": confirmed_by,
                "confirmed_at": confirmed_at,
                "source_session_id": approved.source_session_id,
                "prev_sha256": prev_sha,
                "entry_sha256": entry_sha,
            }
        )
        self._save_doc(doc)
        return {"success": True, "committed": True, "category": category, "entry_sha256": entry_sha}


class DualZoneMemory:
    """Mode-aware facade coordinating SoftMemoryStore + ClinicalFactsStore."""

    def __init__(
        self,
        *,
        mode: RuntimeMode,
        config: MemoryConfig | None = None,
        base_dir: str | Path | None = None,
        approval_queue: WriteApprovalQueue | None = None,
    ) -> None:
        self.mode = mode
        self.config = config or MemoryConfig()
        self.approval_queue = approval_queue or WriteApprovalQueue()
        self.soft = SoftMemoryStore(
            base_dir,
            memory_char_limit=self.config.soft_char_limit,
            user_char_limit=self.config.user_char_limit,
            redirect_clinical=self.config.redirect_clinical_from_soft,
            approval_queue=self.approval_queue,
        )
        self.clinical = ClinicalFactsStore(
            base_dir,
            taint_guard=self.config.taint_guard,
            require_approval=self.config.require_clinical_approval,
        )

    @property
    def enabled(self) -> bool:
        return self.mode == "companion"

    def frozen_snapshot(self) -> str:
        """Build session-start read-only memory block (always empty in data_synth mode)."""
        if not self.enabled:
            return ""
        parts = [p for p in (self.soft.snapshot(), self.clinical.snapshot()) if p]
        return "\n\n".join(parts)

    def write_soft(
        self,
        action: Literal["add", "replace", "remove"],
        target: SoftTarget,
        content: str = "",
        old_text: str = "",
        *,
        source_session_id: str = "",
        tainted: bool = False,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {
                "success": False,
                "blocked": True,
                "error": "Memory writes are disabled in data_synth mode.",
            }
        if action == "add":
            return self.soft.add(target, content, source_session_id=source_session_id, tainted=tainted)
        if action == "replace":
            return self.soft.replace(
                target, old_text, content, source_session_id=source_session_id, tainted=tainted
            )
        if action == "remove":
            return self.soft.remove(target, old_text)
        return {"success": False, "error": f"Unsupported memory action: {action}"}

    def propose_clinical(
        self,
        category: ClinicalCategory,
        value: str,
        *,
        action: Literal["add", "remove"] = "add",
        source_session_id: str = "",
        tainted: bool = False,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {
                "success": False,
                "blocked": True,
                "error": "Clinical fact mutations are disabled in data_synth mode.",
            }
        return self.clinical.propose_update(
            category=category,
            value=value,
            action=action,
            source_session_id=source_session_id,
            tainted=tainted,
            approval_queue=self.approval_queue,
        )

    def approve_clinical(self, item_id: str, *, confirmed_by: str = "owner") -> dict[str, Any]:
        return self.clinical.commit_approved(
            item_id, self.approval_queue, confirmed_by=confirmed_by
        )
