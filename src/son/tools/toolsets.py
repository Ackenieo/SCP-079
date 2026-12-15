"""Domain-partitioned toolset definitions and bundle expansion."""

from __future__ import annotations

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
    "companion": ("browser_action", "tts_speak", "stt_transcribe", "speech_status", "cron_manage"),
    "mcp": ("mcp_status",),
    # High-level bundle names
    "medical_loop": ("read_file", "search_files", "skills_list", "skill_view", "tool_search", "tool_describe"),
    "data_clean": ("read_file", "write_file", "patch_file", "search_files", "shell_exec", "process_manage", "execute_code"),
    "sec_ops": ("read_file", "search_files", "shell_exec", "process_manage", "execute_code", "browser_action"),
}

_BUNDLE_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "medical_loop": ("file", "skills", "deferral", "delegation", "mcp"),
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
        "delegation",
        "companion",
        "mcp",
    ),
    "sec_ops": ("file", "terminal", "code_execution", "workflow", "mcp"),
}

def resolve_toolsets(
    requested: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...]:
    """Expand high-level bundles into concrete toolset names."""
    raw = tuple(requested) if requested else ("medical_loop", "companion")
    expanded: list[str] = []

    for item in raw:
        targets = _BUNDLE_EXPANSIONS.get(item, (item,))
        for ts in targets:
            if ts not in expanded:
                expanded.append(ts)

    if "mcp" not in expanded:
        expanded.append("mcp")

    return tuple(expanded)
