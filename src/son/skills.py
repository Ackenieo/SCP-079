"""Skill persistence and self-evolution loop (disabled in data_synth mode)."""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from son.approval import scan_instruction_injection
from son.config import RuntimeMode, SkillsConfig
from son.paths import skills_dir

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    content: str
    tags: tuple[str, ...] = ()
    read_only: bool = False
    updated_at: str = ""


def _parse_skill_file(path: Path) -> Skill | None:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw
    if raw.startswith("---\n") or raw.startswith("---\r\n"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            loaded = yaml.safe_load(parts[1]) or {}
            if isinstance(loaded, dict):
                meta = loaded
            body = parts[2].lstrip("\r\n")
    name = str(meta.get("name") or path.stem)
    return Skill(
        name=name,
        description=str(meta.get("description") or ""),
        content=body,
        tags=tuple(str(t) for t in (meta.get("tags") or ())),
        read_only=bool(meta.get("read_only", False)),
        updated_at=str(meta.get("updated_at") or ""),
    )


def _render_skill(skill: Skill) -> str:
    fm = {
        "name": skill.name,
        "description": skill.description,
        "tags": list(skill.tags),
        "read_only": skill.read_only,
        "updated_at": skill.updated_at or _utc_now(),
    }
    header = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{header}\n---\n\n{skill.content.strip()}\n"


class SkillStore:
    """Manages Markdown+YAML skills with strict data_synth write isolation."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        mode: RuntimeMode = "companion",
        config: SkillsConfig | None = None,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else skills_dir()
        self.mode = mode
        self.config = config or SkillsConfig()

    @property
    def can_mutate(self) -> bool:
        return self.mode == "companion" and self.config.allow_self_evolution

    def list_skills(self) -> list[Skill]:
        if not self.base_dir.exists():
            return []
        skills: list[Skill] = []
        for path in sorted(self.base_dir.glob("*.md")):
            parsed = _parse_skill_file(path)
            if parsed is not None:
                skills.append(parsed)
        return skills

    def index_block(self) -> str:
        items = self.list_skills()
        if not items:
            return ""
        lines = [f"- {s.name}: {s.description}" for s in items]
        return "[Available Skills]\n" + "\n".join(lines)

    def get_skill(self, name: str) -> Skill | None:
        if not _NAME_RE.match(name):
            return None
        path = self.base_dir / f"{name}.md"
        if not path.exists():
            return None
        return _parse_skill_file(path)

    def upsert_skill(
        self,
        name: str,
        description: str,
        content: str,
        *,
        tags: tuple[str, ...] = (),
        read_only: bool = False,
    ) -> dict[str, Any]:
        if not self.can_mutate:
            return {
                "success": False,
                "blocked": True,
                "error": f"Skill self-evolution is disabled in {self.mode} mode.",
            }
        if not _NAME_RE.match(name):
            return {"success": False, "error": f"Invalid skill name: {name!r}"}
        threats = scan_instruction_injection(content)
        if threats:
            return {
                "success": False,
                "blocked": True,
                "error": f"Blocked unsafe skill content: {', '.join(threats)}",
            }
        existing = self.get_skill(name)
        if existing and existing.read_only:
            return {"success": False, "blocked": True, "error": f"Skill {name!r} is read-only"}
        skill = Skill(
            name=name,
            description=description.strip(),
            content=content.strip(),
            tags=tags,
            read_only=read_only,
            updated_at=_utc_now(),
        )
        _atomic_write(self.base_dir / f"{name}.md", _render_skill(skill))
        return {"success": True, "name": name}

    def archive_skill(self, name: str) -> dict[str, Any]:
        if not self.can_mutate:
            return {
                "success": False,
                "blocked": True,
                "error": f"Skill archiving is disabled in {self.mode} mode.",
            }
        if not _NAME_RE.match(name):
            return {"success": False, "error": f"Invalid skill name: {name!r}"}
        src = self.base_dir / f"{name}.md"
        if not src.exists():
            return {"success": False, "error": f"Skill not found: {name!r}"}
        existing = _parse_skill_file(src)
        if existing and existing.read_only:
            return {"success": False, "blocked": True, "error": f"Skill {name!r} is read-only"}
        archive_dir = self.base_dir / "archived"
        archive_dir.mkdir(parents=True, exist_ok=True)
        os.replace(src, archive_dir / f"{name}.md")
        return {"success": True, "archived": name}


@dataclass
class SkillCurator:
    """Periodic background skill hygiene (no-op in data_synth mode)."""

    store: SkillStore
    max_skills: int = 50

    def maybe_curate(self) -> dict[str, Any]:
        if self.store.mode != "companion" or not self.store.config.curator_enabled:
            return {"ran": False, "reason": f"disabled_in_{self.store.mode}"}
        skills = [s for s in self.store.list_skills() if not s.read_only]
        if len(skills) <= self.max_skills:
            return {"ran": True, "archived": []}
        ordered = sorted(skills, key=lambda s: s.updated_at)
        to_archive = ordered[: len(skills) - self.max_skills]
        archived: list[str] = []
        for sk in to_archive:
            res = self.store.archive_skill(sk.name)
            if res.get("success"):
                archived.append(sk.name)
        return {"ran": True, "archived": archived}
