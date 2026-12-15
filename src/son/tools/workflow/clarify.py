"""Interactive structured clarification tool."""

from __future__ import annotations

from typing import Any


def run_clarify(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    question = str(args.get("question") or "").strip()
    choices = [str(c) for c in (args.get("choices") or ())]
    allow_freeform = bool(args.get("allow_freeform", True))
    if not question:
        return {"success": False, "error": "Clarify question cannot be empty"}

    cb = ctx.get("clarify_callback")
    if callable(cb):
        answer = cb(question, choices, allow_freeform)
        return {
            "success": True,
            "question": question,
            "answer": str(answer),
            "interactive": True,
        }
    return {
        "success": True,
        "awaiting_user_input": True,
        "question": question,
        "choices": choices,
        "allow_freeform": allow_freeform,
    }
