"""Skill structural & formatting linter."""

from __future__ import annotations

import re

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def lint_skill(name: str, description: str, content: str) -> list[str]:
    errors: list[str] = []
    if not _NAME_RE.match(name):
        errors.append("Invalid skill name: must match ^[a-z0-9][a-z0-9_-]{0,63}$")
    if not description.strip() or len(description.strip()) < 5:
        errors.append("Skill description must be at least 5 characters")
    if not content.strip():
        errors.append("Skill content cannot be empty")
    if content.count("```") % 2 != 0:
        errors.append("Unbalanced markdown code fences (```)")
    return errors
