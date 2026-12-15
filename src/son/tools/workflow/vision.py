"""Image validation and vision analysis helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from son.tools.file_ops.paths import resolve_workspace_path

ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def run_vision_analyze(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    path = resolve_workspace_path(str(args["image_path"]), ctx)
    if not path.exists() or not path.is_file():
        return {"success": False, "error": f"Image file not found: {path}"}
    if path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        return {
            "success": False,
            "error": f"Unsupported image format {path.suffix!r}; allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}",
        }
    size = path.stat().st_size
    if size > MAX_IMAGE_BYTES:
        return {"success": False, "error": f"Image exceeds 10MB cap ({size} bytes)"}

    prompt = str(args.get("prompt") or "Describe relevant visual findings concisely.")
    analyzer = ctx.get("vision_analyzer")
    if callable(analyzer):
        analysis = analyzer(path, prompt)
        return {"success": True, "path": str(path), "bytes": size, "analysis": str(analysis)}

    return {
        "success": True,
        "validated": True,
        "path": str(path),
        "format": path.suffix.lower().lstrip("."),
        "bytes": size,
        "prompt": prompt,
    }
