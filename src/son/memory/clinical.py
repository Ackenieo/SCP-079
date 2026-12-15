"""Owner-confirmed hard clinical profile store (CLINICAL_FACTS.json) with SHA-256 ledger."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from son.approval import WriteApprovalQueue, scan_instruction_injection
from son.memory.store import advisory_file_lock, atomic_write_text
from son.paths import memories_dir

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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compute_ledger_hash(entry: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "item_id": entry["item_id"],
            "category": entry["category"],
            "action": entry["action"],
            "value": entry["value"],
            "confirmed_by": entry["confirmed_by"],
            "confirmed_at": entry["confirmed_at"],
            "source_session_id": entry["source_session_id"],
            "prev_sha256": entry["prev_sha256"],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ClinicalFactsStore:
    """Owner-confirmed hard clinical profile (CLINICAL_FACTS.json) with hash-chained ledger."""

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
        atomic_write_text(self.path, json.dumps(doc, ensure_ascii=False, indent=2))

    def get_facts(self) -> dict[str, list[dict[str, Any]]]:
        return self._load_doc()["facts"]

    def get_ledger(self) -> list[dict[str, Any]]:
        return self._load_doc()["ledger"]

    def verify_ledger_integrity(self) -> tuple[bool, int]:
        """Verify SHA-256 hash-chain continuity across all clinical_facts ledger entries."""
        ledger = self.get_ledger()
        prev = "0" * 64
        for idx, entry in enumerate(ledger):
            if entry.get("prev_sha256") != prev:
                return False, idx
            expected = _compute_ledger_hash(entry)
            if entry.get("entry_sha256") != expected:
                return False, idx
            prev = expected
        return True, len(ledger)

    def snapshot(self) -> str:
        facts = self.get_facts()
        lines: list[str] = []
        for cat in VALID_CLINICAL_CATEGORIES:
            items = facts.get(cat) or []
            if items:
                vals = "; ".join(
                    f"{it['value']} (confirmed {it['confirmed_at'][:10]})" for it in items
                )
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
        if not self.require_approval:
            # Same ledger path as owner approval, just auto-confirmed.
            return {**self.commit_approved(item.item_id, approval_queue, confirmed_by="auto"), "item_id": item.item_id}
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
            raise ValueError(
                f"Approval item {item_id!r} has kind {approved.kind!r}, expected 'clinical_facts'"
            )
        payload = approved.payload
        category = payload["category"]
        action = payload.get("action", "add")
        value = str(payload["value"]).strip()

        with advisory_file_lock(self.path):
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
            record = {
                "item_id": item_id,
                "category": category,
                "action": action,
                "value": value,
                "confirmed_by": confirmed_by,
                "confirmed_at": confirmed_at,
                "source_session_id": approved.source_session_id,
                "prev_sha256": prev_sha,
            }
            entry_sha = _compute_ledger_hash(record)
            record["entry_sha256"] = entry_sha
            ledger.append(record)
            self._save_doc(doc)
        return {
            "success": True,
            "committed": True,
            "category": category,
            "entry_sha256": entry_sha,
        }
