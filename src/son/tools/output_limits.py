"""ANSI stripping and oversized tool-output spill storage."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from son.paths import get_son_home

_ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def strip_ansi(text: str) -> str:
    """Remove ANSI/VT100 terminal escape sequences."""
    return _ANSI_RE.sub("", text) if text else text


class ToolResultStorage:
    """Spills oversized tool outputs to <SON_HOME>/tool_results/ with head+tail preview."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        max_inline_chars: int = 24_000,
        preview_chars: int = 2_000,
    ) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self.max_inline_chars = max_inline_chars
        self.preview_chars = preview_chars

    def _dir(self) -> Path:
        return self.base_dir if self.base_dir is not None else (get_son_home() / "tool_results")

    def maybe_spill(self, tool_name: str, result_str: str) -> str:
        if len(result_str) <= self.max_inline_chars:
            return result_str
        out_dir = self._dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact = out_dir / f"{tool_name}_{uuid.uuid4().hex[:10]}.txt"
        artifact.write_text(result_str, encoding="utf-8")

        half = max(200, self.preview_chars // 2)
        head = result_str[:half]
        tail = result_str[-half:]
        return json.dumps(
            {
                "truncated_to_storage": True,
                "tool": tool_name,
                "original_chars": len(result_str),
                "artifact_path": str(artifact),
                "head_preview": head,
                "tail_preview": tail,
            },
            ensure_ascii=False,
        )
