"""TTL-cached portal connector tool definitions under <SON_HOME>/cache."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from son.paths import cache_dir


class PortalToolsCache:
    def __init__(self, path: str | Path | None = None, *, ttl_seconds: float = 300.0) -> None:
        self._path = Path(path) if path is not None else None
        self.ttl_seconds = ttl_seconds

    @property
    def path(self) -> Path:
        return self._path if self._path is not None else (cache_dir() / "connectors_tools.json")

    def get(self, *, now: float | None = None) -> list[dict[str, Any]] | None:
        p = self.path
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        ts = float(data.get("cached_at", 0.0))
        cur = time.time() if now is None else now
        if (cur - ts) > self.ttl_seconds:
            return None
        return list(data.get("tools") or [])

    def put(self, tools: list[dict[str, Any]], *, now: float | None = None) -> None:
        p = self.path
        p.parent.mkdir(parents=True, exist_ok=True)
        cur = time.time() if now is None else now
        p.write_text(
            json.dumps({"cached_at": cur, "tools": tools}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
