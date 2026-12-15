"""Domain-partitioned toolset definitions, bundle expansion, and mode isolation."""

from __future__ import annotations

from son.config import RuntimeMode

TOOLSETS: dict[str, tuple[str, ...]] = {
    "file": ("read_file", "write_file", "patch_file", "search_files"),
    "terminal": ("shell_exec", "process_manage"),
    "code_execution": ("execute_code",),
    "memory": ("memory_manage", "clinical_facts_propose", "session_search"),
    "skills": ("skills_list", "skill_view", "skill_manage"),
    "workflow": ("todo_manage", "clarify", "vision_analyze"),
    "connectors": ("manage_connections", "manage_catalog"),
    "deferral": ("tool_search", "tool_describe"),
    "delegation": ("delegate_task",),
    "companion": ("browser_action", "tts_speak", "stt_transcribe", "cron_manage"),
    "mcp": ("mcp_status",),
    # High-level bundle names
    "medical_loop": ("read_file", "search_files", "skills_list", "skill_view", "tool_search", "tool_describe"),
    "data_clean": ("read_file", "write_file", "patch_file", "search_files", "shell_exec", "process_manage", "execute_code"),
    "sec_ops": ("read_file", "search_files", "shell_exec", "process_manage", "execute_code", "browser_action"),
}

_BUNDLE_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "medical_loop": ("file", "skills", "deferral", "mcp"),
    "data_clean": ("file", "terminal", "code_execution", "mcp"),
    "companion": (
        "file",
        "terminal",
        "code_execution",
        "memory",
        "skills",
        "workflow",
        "connectors",
        "deferral",
        "companion",
        "mcp",
    ),
    "sec_ops": ("file", "terminal", "code_execution", "workflow", "mcp"),
}

_DATA_SYNTH_FORBIDDEN_TOOLSETS = frozenset({"companion", "cron", "memory", "connectors"})


def resolve_toolsets(
    mode: RuntimeMode,
    requested: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...]:
    """Expand high-level bundles and filter forbidden toolsets in data_synth mode."""
    raw = tuple(requested) if requested else ("medical_loop", "companion")
    expanded: list[str] = []

    for item in raw:
        if mode == "data_synth" and item in _DATA_SYNTH_FORBIDDEN_TOOLSETS:
            continue
        targets = _BUNDLE_EXPANSIONS.get(item, (item,))
        for ts in targets:
            if mode == "data_synth" and ts in _DATA_SYNTH_FORBIDDEN_TOOLSETS:
                continue
            if ts not in expanded:
                expanded.append(ts)

    if mode == "data_synth":
        for req in ("file", "skills", "deferral", "mcp"):
            if req not in expanded:
                expanded.append(req)
    elif "mcp" not in expanded:
        expanded.append("mcp")

    return tuple(expanded)
