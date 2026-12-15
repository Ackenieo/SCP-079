"""Tool argument coercion and provider-safe JSON Schema sanitization."""

from __future__ import annotations

import json
from typing import Any

_STRIP_KEYS = frozenset({"$schema", "$id", "$comment", "title"})


def sanitize_tool_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip unsupported JSON-Schema meta keys and ensure valid object structure."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in _STRIP_KEYS:
            continue
        if k == "additionalProperties" and v not in (True, False) and not isinstance(v, dict):
            continue
        if k == "properties" and isinstance(v, dict):
            cleaned[k] = {pk: sanitize_tool_schema(pv) if isinstance(pv, dict) else pv for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            cleaned[k] = sanitize_tool_schema(v)
        elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
            cleaned[k] = [sanitize_tool_schema(item) if isinstance(item, dict) else item for item in v]
        else:
            cleaned[k] = v

    if cleaned.get("type") == "object" and "properties" not in cleaned:
        cleaned["properties"] = {}
    return cleaned


def _coerce_scalar(value: Any, target_type: str) -> Any:
    if not isinstance(value, str):
        return value
    s = value.strip()
    if target_type == "integer":
        if s.lstrip("+-").isdigit():
            try:
                return int(s)
            except ValueError:
                return value
        return value
    if target_type == "number":
        try:
            return float(s)
        except ValueError:
            return value
    if target_type == "boolean":
        low = s.lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        return value
    if target_type in ("array", "object"):
        if (target_type == "array" and s.startswith("[")) or (
            target_type == "object" and s.startswith("{")
        ):
            try:
                parsed = json.loads(s)
                if (target_type == "array" and isinstance(parsed, list)) or (
                    target_type == "object" and isinstance(parsed, dict)
                ):
                    return parsed
            except json.JSONDecodeError:
                return value
    return value


def coerce_tool_args(args: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
    """Safely coerce stringified primitive/JSON values to match schema types."""
    if not isinstance(args, dict):
        return args
    props = parameters.get("properties") or {}
    out: dict[str, Any] = {}
    for k, v in args.items():
        spec = props.get(k)
        if isinstance(spec, dict) and v is not None:
            expected = spec.get("type")
            if isinstance(expected, str) and expected != "string":
                out[k] = _coerce_scalar(v, expected)
                continue
        out[k] = v
    return out
