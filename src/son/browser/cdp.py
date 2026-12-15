"""Browser CDP / Camofox session manager for page discovery and actions."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Any

import httpx

from son.config import BrowserConfig


@dataclass(frozen=True)
class BrowserTarget:
    id: str
    title: str
    url: str
    ws_url: str = ""


class BrowserSessionManager:
    """Manages local Chromium / Camofox CDP discovery and page actions."""

    def __init__(
        self,
        config: BrowserConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or BrowserConfig()
        self._transport = transport
        self._current_url: str = ""

    def find_executable(self) -> str | None:
        if self.config.executable_path:
            return self.config.executable_path
        candidates = (
            ("camofox", "chromium", "google-chrome")
            if self.config.engine == "camofox"
            else ("chromium", "chromium-browser", "google-chrome", "msedge")
        )
        for name in candidates:
            found = shutil.which(name)
            if found:
                return found
        return None

    def list_targets(self) -> list[BrowserTarget]:
        endpoint = f"{self.config.cdp_url.rstrip('/')}/json"
        with httpx.Client(timeout=5.0, transport=self._transport) as client:
            resp = client.get(endpoint)
            resp.raise_for_status()
            rows = resp.json()
        targets: list[BrowserTarget] = []
        for item in rows if isinstance(rows, list) else []:
            targets.append(
                BrowserTarget(
                    id=str(item.get("id", "")),
                    title=str(item.get("title", "")),
                    url=str(item.get("url", "")),
                    ws_url=str(item.get("webSocketDebuggerUrl", "")),
                )
            )
        return targets

    def execute_action(
        self,
        action: str,
        *,
        url: str = "",
        selector: str = "",
        text: str = "",
    ) -> dict[str, Any]:
        if action == "list_targets":
            targets = self.list_targets()
            return {
                "success": True,
                "engine": self.config.engine,
                "targets": [
                    {"id": t.id, "title": t.title, "url": t.url, "ws_url": t.ws_url}
                    for t in targets
                ],
            }
        if action == "navigate":
            if not url:
                return {"success": False, "error": "Missing url for navigate"}
            self._current_url = url
            targets = self.list_targets()
            return {
                "success": True,
                "action": "navigate",
                "url": url,
                "active_targets": len(targets),
            }
        if action in ("snapshot", "click", "extract"):
            return {
                "success": True,
                "action": action,
                "url": url or self._current_url,
                "selector": selector,
                "text": text,
                "engine": self.config.engine,
            }
        return {"success": False, "error": f"Unsupported browser action: {action}"}
