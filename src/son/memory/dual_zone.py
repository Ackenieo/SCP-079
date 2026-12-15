"""Mode-aware DualZoneMemory facade coordinating SoftMemoryStore + ClinicalFactsStore."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from son.approval import WriteApprovalQueue
from son.config import MemoryConfig, RuntimeMode
from son.memory.clinical import ClinicalCategory, ClinicalFactsStore
from son.memory.store import SoftMemoryStore, SoftTarget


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
            return self.soft.add(
                target, content, source_session_id=source_session_id, tainted=tainted
            )
        if action == "replace":
            return self.soft.replace(
                target,
                old_text,
                content,
                source_session_id=source_session_id,
                tainted=tainted,
            )
        if action == "remove":
            return self.soft.remove(target, old_text)
        return {"success": False, "error": f"Unsupported memory action: {action}"}

    def apply_soft_operations(
        self,
        target: SoftTarget,
        operations: list[dict[str, Any]],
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
        return self.soft.apply_operations(
            target, operations, source_session_id=source_session_id, tainted=tainted
        )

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

    def verify_clinical_ledger(self) -> tuple[bool, int]:
        return self.clinical.verify_ledger_integrity()

    def health(self) -> dict[str, Any]:
        ok, count = self.clinical.verify_ledger_integrity()
        return {
            "mode": self.mode,
            "enabled": self.enabled,
            "soft": self.soft.stats(),
            "clinical_ledger_ok": ok,
            "clinical_ledger_entries": count,
            "pending_approvals": len(self.approval_queue.list_pending()),
        }
