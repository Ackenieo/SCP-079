"""Per-session task checklist store (TodoStore)."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

TodoStatus = Literal["pending", "in_progress", "completed", "cancelled"]


@dataclass
class TodoItem:
    id: str
    content: str
    status: TodoStatus = "pending"


class TodoStore:
    def __init__(self) -> None:
        self._items: list[TodoItem] = []

    def handle(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "list")
        if action == "list":
            return {"success": True, "todos": [asdict(t) for t in self._items]}
        if action == "add":
            item = TodoItem(
                id=str(args.get("id") or uuid.uuid4().hex[:6]),
                content=str(args.get("content") or "").strip(),
                status=args.get("status", "pending"),
            )
            if not item.content:
                return {"success": False, "error": "Todo content cannot be empty"}
            self._items.append(item)
            return {"success": True, "todo": asdict(item), "todos": [asdict(t) for t in self._items]}
        if action in ("update", "complete"):
            tid = str(args.get("id") or "")
            for item in self._items:
                if item.id == tid:
                    if action == "complete":
                        item.status = "completed"
                    elif "status" in args:
                        item.status = args["status"]
                    if "content" in args and args["content"]:
                        item.content = str(args["content"])
                    return {"success": True, "todo": asdict(item), "todos": [asdict(t) for t in self._items]}
            return {"success": False, "error": f"Todo id not found: {tid}"}
        if action == "remove":
            tid = str(args.get("id") or "")
            before = len(self._items)
            self._items = [t for t in self._items if t.id != tid]
            return {"success": len(self._items) < before, "todos": [asdict(t) for t in self._items]}
        return {"success": False, "error": f"Unknown todo action: {action}"}
