"""Tool registry, schema validation, hook middleware dispatch, and taint tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from son.hooks import HookBus
from son.tools.arg_coercion import coerce_tool_args, sanitize_tool_schema
from son.tools.output_limits import ToolResultStorage

ToolHandler = Callable[[dict[str, Any], dict[str, Any]], Any]
ToolCheckFn = Callable[[dict[str, Any]], bool]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    toolset: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    check_fn: ToolCheckFn | None = None
    untrusted_output: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": sanitize_tool_schema(self.parameters),
            },
        }


@dataclass(frozen=True)
class ToolDispatchResult:
    output: str
    tainted: bool = False
    blocked: bool = False


def validate_tool_args(args: dict[str, Any], parameters: dict[str, Any]) -> str | None:
    """Lightweight JSON-Schema validation for required keys & primitive types."""
    if not isinstance(args, dict):
        return "Tool arguments must be a JSON object"
    required = parameters.get("required") or []
    for key in required:
        if key not in args:
            return f"Missing required argument: {key}"
    props = parameters.get("properties") or {}
    type_map: dict[str, type | tuple[type, ...]] = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    for key, val in args.items():
        if key not in props or val is None:
            continue
        expected = props[key].get("type")
        py_type = type_map.get(expected)
        if py_type is not None:
            if expected == "integer" and isinstance(val, bool):
                return f"Argument {key!r} must be integer, got bool"
            if not isinstance(val, py_type):
                return f"Argument {key!r} expected {expected}, got {type(val).__name__}"
    return None


def _normalize_output(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    return json.dumps(raw, ensure_ascii=False)


class ToolRegistry:
    """Central registry for builtin, edge, and MCP tools."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def unregister(self, name: str) -> None:
        self._specs.pop(name, None)

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def list_names(self) -> list[str]:
        return list(self._specs.keys())

    def get_schemas(
        self,
        *,
        toolsets: tuple[str, ...] | list[str] | set[str] | None = None,
        include: tuple[str, ...] | list[str] | set[str] | None = None,
        exclude: tuple[str, ...] | list[str] | set[str] | None = None,
        context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        ctx = context or {}
        allowed_sets = set(toolsets) if toolsets is not None else None
        include_set = set(include) if include else None
        exclude_set = set(exclude) if exclude else set()

        schemas: list[dict[str, Any]] = []
        for spec in self._specs.values():
            if spec.name in exclude_set:
                continue
            # include narrows the toolset/mode filter; it must never widen it.
            if allowed_sets is not None and spec.toolset not in allowed_sets:
                continue
            if include_set is not None and spec.name not in include_set:
                continue
            if spec.check_fn is not None and not spec.check_fn(ctx):
                continue
            schemas.append(spec.to_openai_schema())
        return schemas

    def dispatch(
        self,
        name: str,
        args: dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
        hook_bus: HookBus | None = None,
    ) -> ToolDispatchResult:
        ctx = context or {}
        spec = self._specs.get(name)
        if spec is None:
            return ToolDispatchResult(
                output=json.dumps({"success": False, "error": f"Unknown tool: {name}"}),
                tainted=False,
                blocked=False,
            )
        if spec.check_fn is not None and not spec.check_fn(ctx):
            return ToolDispatchResult(
                output=json.dumps({"success": False, "error": f"Tool {name!r} is disabled in current mode/context"}),
                tainted=False,
                blocked=True,
            )

        coerced_args = coerce_tool_args(args, spec.parameters)
        err = validate_tool_args(coerced_args, spec.parameters)
        if err is not None:
            return ToolDispatchResult(
                output=json.dumps({"success": False, "error": err}),
                tainted=False,
                blocked=False,
            )

        effective_args = dict(coerced_args)
        if hook_bus is not None:
            decision = hook_bus.run_pre_tool_call(name, effective_args, ctx)
            if decision.action == "block":
                return ToolDispatchResult(
                    output=json.dumps(
                        {"success": False, "blocked": True, "error": decision.message or f"Blocked by hook: {name}"}
                    ),
                    tainted=False,
                    blocked=True,
                )
            if decision.action == "modify" and isinstance(decision.payload, dict):
                effective_args = decision.payload

        try:
            raw_result = spec.handler(effective_args, ctx)
            result_str = _normalize_output(raw_result)
        except Exception as exc:
            result_str = json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)

        if hook_bus is not None:
            result_str = hook_bus.run_transform_tool_result(name, effective_args, result_str, ctx)
            hook_bus.run_post_tool_call(name, effective_args, result_str, ctx)

        storage = ctx.get("tool_result_storage")
        if storage is None:
            storage = ToolResultStorage()
        result_str = storage.maybe_spill(name, result_str)

        return ToolDispatchResult(
            output=result_str,
            tainted=spec.untrusted_output,
            blocked=False,
        )
