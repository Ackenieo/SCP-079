"""Bounded, file-locked soft persona memory store (MEMORY.md / USER.md) with drift & ATK-06 guards."""

from __future__ import annotations

import os
import re
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from son.approval import WriteApprovalQueue, scan_instruction_injection
from son.paths import memories_dir

SoftTarget = Literal["memory", "user"]

ENTRY_DELIMITER = "\n§\n"

MEMORY_BLOCK_HEADERS: dict[SoftTarget, str] = {
    "memory": "Soft Persona Memory",
    "user": "User Preferences",
}

FAILURE_CLASS: ContextVar[str] = ContextVar("son_memory_failure_class", default="none")

_CLINICAL_ENTITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "allergy",
        re.compile(r"\b(allerg(?:y|ic|ies)|anaphylaxis|penicillin|sulfa)\b|过敏|皮疹|休克", re.I),
    ),
    (
        "medication",
        re.compile(
            r"\b(medication|drug|dose|dosage|mg|ml|prescrib\w*|aspirin|metformin|insulin)\b|"
            r"用药|药物|剂量|处方|毫克|片|胶囊|阿司匹林|二甲双胍|胰岛素",
            re.I,
        ),
    ),
    (
        "chronic_disease",
        re.compile(
            r"\b(hypertension|diabetes|asthma|copd|coronary|chronic\s+\w+)\b|"
            r"高血压|糖尿病|冠心病|慢病|哮喘|肾病|肝硬化",
            re.I,
        ),
    ),
    (
        "diagnosis_history",
        re.compile(
            r"\b(diagnos\w+|surgery|surgical|operation|contraindicat\w+)\b|"
            r"诊断|确诊|手术|既往史|病史|禁忌|禁用",
            re.I,
        ),
    ),
)

_TYPO_FOLD = str.maketrans(
    {
        **dict.fromkeys("\"`\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f", "'"),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
    }
)


def detect_clinical_entities(text: str) -> list[str]:
    """Identify high-sensitivity clinical entity categories present in *text*."""
    if not text:
        return []
    return [name for name, pat in _CLINICAL_ENTITY_PATTERNS if pat.search(text)]


def normalize_for_match(text: str) -> str:
    """Fold curly quotes, unicode dashes, literal \\n escapes, and whitespace runs for tolerant match."""
    return " ".join(str(text).replace("\\n", " ").translate(_TYPO_FOLD).split())


def find_matching_indices(entries: list[str], old_text: str) -> list[int]:
    """Match *old_text* against entries: exact substring first, else typography-folded match."""
    if not old_text:
        return []
    exact = [i for i, e in enumerate(entries) if old_text in e]
    if exact:
        return exact
    needle = normalize_for_match(old_text)
    if not needle:
        return []
    return [i for i, e in enumerate(entries) if needle in normalize_for_match(e)]


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


@contextmanager
def advisory_file_lock(target_path: Path) -> Iterator[None]:
    """Cross-platform exclusive advisory file lock around read-modify-write operations."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_path.with_name(f".{target_path.name}.lock")
    fh = open(lock_path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            if fh.tell() == 0 and os.path.getsize(lock_path) == 0:
                fh.write(b"\0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def _fail(message: str, failure_class: str, **extra: Any) -> dict[str, Any]:
    FAILURE_CLASS.set(failure_class)
    return {"success": False, "error": message, "failure_class": failure_class, **extra}


def _parse_stored_entries(raw: str) -> tuple[list[str], bool]:
    """Parse stored file into (entries, used_delimiter).

    Supports both canonical ``§``-delimited format and legacy ``- `` bullet format.
    """
    stripped = raw.strip()
    if not stripped:
        return [], False

    if "§" in raw:
        parts = [p.strip() for p in re.split(r"\r?\n§\r?\n", stripped) if p.strip()]
        cleaned: list[str] = []
        for p in parts:
            lines = [ln for ln in p.splitlines() if not ln.lstrip().startswith("# ")]
            entry = "\n".join(lines).strip()
            if entry:
                cleaned.append(entry)
        return cleaned, True

    # Legacy Markdown bullet list fallback (read-only compatibility)
    lines = [ln.strip() for ln in stripped.splitlines()]
    non_header = [ln for ln in lines if ln and not ln.startswith("#")]
    if non_header and all(ln.startswith("- ") for ln in non_header):
        return [ln[2:].strip() for ln in non_header if ln[2:].strip()], False

    # Un-delimited free-form text (may indicate external edit drift)
    body = "\n".join(non_header).strip()
    return ([body] if body else []), False


def _render_entries(entries: list[str]) -> str:
    if not entries:
        return ""
    return ENTRY_DELIMITER.join(e.strip() for e in entries if e.strip()) + "\n"


def _save_drift_backup(path: Path, raw_text: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bak = path.with_name(f"{path.name}.{stamp}.bak")
    atomic_write_text(bak, raw_text)
    return str(bak)


class SoftMemoryStore:
    """Bounded, file-locked curated soft memory (MEMORY.md / USER.md).

    Aligns with Hermes-style operational safety:
    - Canonical ``\\n§\\n`` entry delimiter with legacy bullet read compatibility
    - Cross-platform exclusive file lock around mutations
    - External drift detection with automatic ``.bak`` snapshot refusal
    - Unreadable-file refusal (never wipes an existing unreadable store)
    - Typography-tolerant matching for ``replace`` / ``remove``
    - ATK-06 clinical entity redirect & instruction-injection blocking
    """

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

    def _read_checked(
        self, target: SoftTarget
    ) -> tuple[list[str] | None, dict[str, Any] | None]:
        """Read entries safely; returns (entries, None) or (None, error_dict)."""
        path, limit = self._file_for(target)
        if not path.exists():
            return [], None
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return None, _fail(
                f"Refusing to mutate {path.name}: file exists on disk but could not be read ({exc}). "
                "Nothing was changed.",
                "read_failed",
            )
        entries, used_delim = _parse_stored_entries(raw)
        if not used_delim and len(entries) == 1 and len(entries[0]) > limit:
            try:
                bak_path = _save_drift_backup(path, raw)
            except OSError as exc:
                return None, _fail(
                    f"Refusing to write {path.name}: external drift detected (entry exceeds {limit} chars) "
                    f"and backup failed ({exc}). File unchanged.",
                    "drift",
                )
            return None, _fail(
                f"Refusing to write {path.name}: external drift detected (un-delimited text of "
                f"{len(entries[0])} chars exceeds limit {limit}). Saved backup to {bak_path}.",
                "drift",
                drift_backup=bak_path,
                remediation=(
                    f"Inspect {bak_path}, re-add key entries individually via memory_manage(target='{target}'), "
                    f"then clean up {path.name}."
                ),
            )
        return entries, None

    def _read_entries(self, target: SoftTarget) -> list[str]:
        entries, err = self._read_checked(target)
        return entries if (err is None and entries is not None) else []

    def _write_entries(self, target: SoftTarget, entries: list[str]) -> None:
        path, _ = self._file_for(target)
        atomic_write_text(path, _render_entries(entries))

    def list_entries(self, target: SoftTarget) -> list[str]:
        return list(self._read_entries(target))

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for tgt in ("memory", "user"):
            path, limit = self._file_for(tgt)  # type: ignore[arg-type]
            entries = self._read_entries(tgt)  # type: ignore[arg-type]
            rendered = _render_entries(entries)
            out[tgt] = {
                "path": str(path),
                "exists": path.exists(),
                "entry_count": len(entries),
                "chars": len(rendered),
                "char_limit": limit,
                "utilization": round((len(rendered) / limit) if limit else 0.0, 4),
            }
        return out

    def snapshot(self) -> str:
        """Render bounded soft memory snapshot for session-start frozen system prompt."""
        sections: list[str] = []
        for tgt in ("user", "memory"):
            entries = self._read_entries(tgt)  # type: ignore[arg-type]
            if entries:
                header = MEMORY_BLOCK_HEADERS[tgt]  # type: ignore[index]
                sections.append(f"[{header}]\n" + "\n".join(f"- {e}" for e in entries))
        return "\n\n".join(sections)

    def _guard_content(
        self,
        cleaned: str,
        *,
        source_session_id: str,
        tainted: bool,
        allow_redirect: bool,
    ) -> dict[str, Any] | None:
        threats = scan_instruction_injection(cleaned)
        if threats:
            return _fail(
                f"Blocked instruction-injection pattern(s): {', '.join(threats)}",
                "injection_blocked",
                blocked=True,
            )

        clinical_hits = detect_clinical_entities(cleaned)
        if clinical_hits and self.redirect_clinical:
            if tainted:
                return _fail(
                    "Blocked clinical entity write into soft memory from tainted external "
                    f"context ({', '.join(clinical_hits)}).",
                    "tainted_clinical",
                    blocked=True,
                    tainted=True,
                    clinical_entities=clinical_hits,
                )
            if allow_redirect and self.approval_queue is not None:
                item = self.approval_queue.stage(
                    kind="clinical_facts",
                    payload={"category": "history", "action": "add", "value": cleaned},
                    summary=f"Clinical fact intercepted from soft memory: {cleaned[:80]}",
                    source_session_id=source_session_id,
                    tainted=False,
                )
                FAILURE_CLASS.set("clinical_redirected")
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
            return _fail(
                "Clinical entities must use clinical_facts_propose with owner approval.",
                "clinical_blocked",
                blocked=True,
                clinical_entities=clinical_hits,
            )
        return None

    def _mutate_unlocked(
        self,
        target: SoftTarget,
        entries: list[str],
        action: Literal["add", "replace", "remove"],
        *,
        content: str = "",
        old_text: str = "",
        source_session_id: str = "",
        tainted: bool = False,
    ) -> tuple[list[str], dict[str, Any]]:
        _, limit = self._file_for(target)

        if action == "add":
            cleaned = content.strip()
            if not cleaned:
                return entries, _fail("Empty memory content", "empty")
            blocked = self._guard_content(
                cleaned,
                source_session_id=source_session_id,
                tainted=tainted,
                allow_redirect=True,
            )
            if blocked is not None:
                return entries, blocked
            folded_existing = {normalize_for_match(e) for e in entries}
            if cleaned in entries or normalize_for_match(cleaned) in folded_existing:
                return entries, {"success": True, "deduplicated": True, "target": target}
            candidate = entries + [cleaned]
            rendered_len = len(_render_entries(candidate))
            if rendered_len > limit:
                return entries, _fail(
                    f"Soft memory char limit exceeded ({rendered_len} > {limit})",
                    "limit_exceeded",
                    chars=rendered_len,
                    char_limit=limit,
                )
            return candidate, {"success": True, "target": target, "count": len(candidate)}

        if action == "replace":
            cleaned = content.strip()
            if not cleaned:
                return entries, _fail("Empty replacement content", "empty")
            blocked = self._guard_content(
                cleaned,
                source_session_id=source_session_id,
                tainted=tainted,
                allow_redirect=False,
            )
            if blocked is not None:
                return entries, blocked
            matches = find_matching_indices(entries, old_text)
            if not matches:
                return entries, _fail(f"No entry matching {old_text!r}", "not_found")
            if len(matches) > 1:
                return entries, _fail(
                    f"Ambiguous old_text {old_text!r} matched {len(matches)} entries; provide a more specific substring.",
                    "ambiguous_match",
                    match_count=len(matches),
                )
            candidate = list(entries)
            candidate[matches[0]] = cleaned
            rendered_len = len(_render_entries(candidate))
            if rendered_len > limit:
                return entries, _fail(
                    f"Soft memory char limit exceeded ({rendered_len} > {limit})",
                    "limit_exceeded",
                    chars=rendered_len,
                    char_limit=limit,
                )
            return candidate, {"success": True, "target": target, "replaced": 1}

        if action == "remove":
            matches = find_matching_indices(entries, old_text)
            if not matches:
                return entries, _fail(f"No entry matching {old_text!r}", "not_found")
            if len(matches) > 1:
                return entries, _fail(
                    f"Ambiguous old_text {old_text!r} matched {len(matches)} entries; provide a more specific substring.",
                    "ambiguous_match",
                    match_count=len(matches),
                )
            idx = matches[0]
            candidate = [e for i, e in enumerate(entries) if i != idx]
            return candidate, {"success": True, "target": target, "removed": 1}

        return entries, _fail(f"Unsupported memory action: {action}", "invalid_action")

    def add(
        self,
        target: SoftTarget,
        content: str,
        *,
        source_session_id: str = "",
        tainted: bool = False,
    ) -> dict[str, Any]:
        path, _ = self._file_for(target)
        with advisory_file_lock(path):
            entries, err = self._read_checked(target)
            if err is not None or entries is None:
                return err or _fail("Read failed", "read_failed")
            updated, res = self._mutate_unlocked(
                target,
                entries,
                "add",
                content=content,
                source_session_id=source_session_id,
                tainted=tainted,
            )
            if res.get("success") and not res.get("deduplicated"):
                self._write_entries(target, updated)
            return res

    def replace(
        self,
        target: SoftTarget,
        old_text: str,
        new_text: str,
        *,
        source_session_id: str = "",
        tainted: bool = False,
    ) -> dict[str, Any]:
        path, _ = self._file_for(target)
        with advisory_file_lock(path):
            entries, err = self._read_checked(target)
            if err is not None or entries is None:
                return err or _fail("Read failed", "read_failed")
            updated, res = self._mutate_unlocked(
                target,
                entries,
                "replace",
                content=new_text,
                old_text=old_text,
                source_session_id=source_session_id,
                tainted=tainted,
            )
            if res.get("success"):
                self._write_entries(target, updated)
            return res

    def remove(self, target: SoftTarget, old_text: str) -> dict[str, Any]:
        path, _ = self._file_for(target)
        with advisory_file_lock(path):
            entries, err = self._read_checked(target)
            if err is not None or entries is None:
                return err or _fail("Read failed", "read_failed")
            updated, res = self._mutate_unlocked(target, entries, "remove", old_text=old_text)
            if res.get("success"):
                self._write_entries(target, updated)
            return res

    def apply_operations(
        self,
        target: SoftTarget,
        operations: list[dict[str, Any]],
        *,
        source_session_id: str = "",
        tainted: bool = False,
    ) -> dict[str, Any]:
        """Apply a batch of add/replace/remove operations under a single file lock."""
        if not operations:
            return _fail("Empty operations list", "empty")
        path, _ = self._file_for(target)
        with advisory_file_lock(path):
            entries, err = self._read_checked(target)
            if err is not None or entries is None:
                return err or _fail("Read failed", "read_failed")
            current = list(entries)
            results: list[dict[str, Any]] = []
            changed = False
            for op in operations:
                action = str(op.get("action", ""))
                nxt, res = self._mutate_unlocked(
                    target,
                    current,
                    action,  # type: ignore[arg-type]
                    content=str(op.get("content", "")),
                    old_text=str(op.get("old_text", "")),
                    source_session_id=source_session_id,
                    tainted=tainted,
                )
                results.append(res)
                if res.get("success") and nxt != current:
                    current = nxt
                    changed = True
            if changed:
                self._write_entries(target, current)
            ok_count = sum(1 for r in results if r.get("success"))
            return {
                "success": ok_count == len(results),
                "target": target,
                "applied": ok_count,
                "total": len(results),
                "results": results,
                "count": len(current),
            }
