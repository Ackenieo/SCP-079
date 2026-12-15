"""Central builtin tool discovery orchestrator across functional domain packages."""

from __future__ import annotations

from son.tools.registry import ToolRegistry


def discover_builtin_tools(registry: ToolRegistry) -> None:
    """Import and register all functional domain packages into *registry*."""
    from son.browser.tool import register_browser_tools
    from son.cron.tool import register_cron_tools
    from son.speech.tool import register_speech_tools
    from son.tools.code_exec.tool import register_code_exec_tools
    from son.tools.connectors.tool import register_connector_tools
    from son.tools.deferral import register_deferral_tools
    from son.tools.file_ops.tool import register_file_tools
    from son.tools.mcp.tool import register_mcp_inspection_tools
    from son.tools.memory.tool import register_memory_tools
    from son.tools.skills.tool import register_skill_tools
    from son.tools.terminal.tool import register_terminal_tools
    from son.tools.workflow.tool import register_workflow_tools

    register_file_tools(registry)
    register_terminal_tools(registry)
    register_code_exec_tools(registry)
    register_memory_tools(registry)
    register_skill_tools(registry)
    register_workflow_tools(registry)
    register_deferral_tools(registry)
    register_connector_tools(registry)
    register_mcp_inspection_tools(registry)
    register_browser_tools(registry)
    register_speech_tools(registry)
    register_cron_tools(registry)


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Backward-compatible alias for :func:`discover_builtin_tools`."""
    discover_builtin_tools(registry)
