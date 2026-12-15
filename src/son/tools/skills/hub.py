"""Skill provenance lockfile and local audited skill hub."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from son.paths import skills_dir
from son.skills import SkillStore
from son.tools.skills.guard import audit_skill_content
from son.tools.skills.linter import lint_skill


class SkillProvenanceLock:
    """Records SHA-256 provenance of installed skills under <SON_HOME>/skills/skill_lock.json."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else None

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else (skills_dir() / "skill_lock.json")

    def _load(self) -> dict[str, dict[str, Any]]:
        p = self.path
        if not p.exists():
            return {}
        loaded = json.loads(p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}

    def record(self, name: str, content: str, *, source: str = "local") -> str:
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        data = self._load()
        data[name] = {
            "sha256": digest,
            "source": source,
            "installed_at": datetime.now(timezone.utc).isoformat(),
        }
        p = self.path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return digest

    def get(self, name: str) -> dict[str, Any] | None:
        return self._load().get(name)


class LocalSkillHub:
    """Audited installation wrapper around SkillStore + SkillProvenanceLock."""

    def __init__(self, store: SkillStore, lock: SkillProvenanceLock | None = None) -> None:
        self.store = store
        self.lock = lock or SkillProvenanceLock()

    def install(
        self,
        name: str,
        description: str,
        content: str,
        *,
        source: str = "local",
    ) -> dict[str, Any]:
        lint_errs = lint_skill(name, description, content)
        if lint_errs:
            return {"success": False, "lint_errors": lint_errs, "error": "; ".join(lint_errs)}
        findings = audit_skill_content(content)
        if findings:
            return {
                "success": False,
                "blocked": True,
                "security_findings": findings,
                "error": f"Skill audit blocked unsafe content: {', '.join(findings)}",
            }
        res = self.store.upsert_skill(name, description, content)
        if res.get("success"):
            digest = self.lock.record(name, content, source=source)
            res["sha256"] = digest
        return res
