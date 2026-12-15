"""Hermes-style Doctor CLI entrypoint (`doctor -q`, `doctor chat`, `son ...`)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

from son.agent import AgentCore
from son.approval import WriteApprovalQueue
from son.config import SonConfig, load_config
from son.cron.scheduler import CronJobStore
from son.memory import DualZoneMemory
from son.paths import get_son_home
from son.tools.mcp_client import client_from_config

_GOLD = "\033[38;2;255;215;0m"
_AMBER = "\033[38;2;255;191;0m"
_BRONZE = "\033[38;2;205;127;50m"
_DIM = "\033[2m"
_BOLD = "\033[1m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_RST = "\033[0m"

_DOCTOR_LOGO: tuple[tuple[str, str], ...] = (
    (_GOLD,   "██████╗  ██████╗  ██████╗████████╗ ██████╗ ██████╗ "),
    (_GOLD,   "██╔══██╗██╔═══██╗██╔════╝╚══██╔══╝██╔═══██╗██╔══██╗"),
    (_AMBER,  "██║  ██║██║   ██║██║        ██║   ██║   ██║██████╔╝"),
    (_AMBER,  "██║  ██║██║   ██║██║        ██║   ██║   ██║██╔══██╗"),
    (_BRONZE, "██████╔╝╚██████╔╝╚██████╗   ██║   ╚██████╔╝██║  ██║"),
    (_BRONZE, "╚═════╝  ╚═════╝  ╚═════╝   ╚═╝    ╚═════╝ ╚═╝  ╚═╝"),
)


def _enable_windows_console() -> None:
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass
    try:
        kernel32 = ctypes.windll.kernel32
        for handle_id in (-11, -12):  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE
            h = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            if h and kernel32.GetConsoleMode(h, ctypes.byref(mode)):
                kernel32.SetConsoleMode(h, mode.value | 0x0004)
    except Exception:
        pass


def _use_color(stream: TextIO | None = None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    target = stream or sys.stdout
    isatty = getattr(target, "isatty", None)
    return bool(callable(isatty) and isatty())


def _c(code: str, text: str, *, stream: TextIO | None = None) -> str:
    return f"{code}{text}{_RST}" if _use_color(stream) else text


def _disp_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _clip_disp(text: str, max_w: int) -> str:
    if _disp_width(text) <= max_w:
        return text
    out: list[str] = []
    w = 0
    for ch in text:
        cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if w + cw + 1 > max_w:
            break
        out.append(ch)
        w += cw
    return "".join(out) + "…"


def _panel_width() -> int:
    cols = shutil.get_terminal_size((84, 24)).columns
    return max(56, min(cols - 2, 88))


def _render_banner(
    agent: AgentCore,
    workspace_dir: Path,
    trace: bool,
    *,
    stream: TextIO | None = None,
) -> str:
    w = _panel_width()
    inner = w - 4
    lines = [_c(color, row, stream=stream) for color, row in _DOCTOR_LOGO]

    title = " Doctor Agent "
    top_fill = max(0, (w - 2) - 1 - len(title))
    lines.append(_c(_AMBER, f"╭─{title}{'─' * top_fill}╮", stream=stream))

    facts_n = sum(len(v) for v in agent.memory.clinical.get_facts().values())
    user_n = len(agent.memory.soft.list_entries("user"))
    mem_n = len(agent.memory.soft.list_entries("memory"))
    tools_n = len(agent._active_schemas())
    rows = [
        ("Model", agent.config.llm.model),
        ("Session", agent.session_id),
        ("Workspace", str(workspace_dir)),
        ("Home", str(get_son_home())),
        ("Tools", f"{tools_n} active · Trace {'on' if trace else 'off'}"),
        ("Memory", f"user={user_n} notes={mem_n} clinical={facts_n}"),
        ("Commands", "/memory  /workspace  /trace  /status  /exit"),
    ]
    for label, val in rows:
        raw_text = f"{label:<9} · {val}"
        clipped = _clip_disp(raw_text, inner)
        pad = max(0, inner - _disp_width(clipped))
        lbl, rest = clipped[:9], clipped[9:]
        body = f"{_c(_GOLD + _BOLD, lbl, stream=stream)}{rest}{' ' * pad}"
        lines.append(f"{_c(_AMBER, '│', stream=stream)} {body} {_c(_AMBER, '│', stream=stream)}")
    lines.append(_c(_AMBER, f"╰{'─' * (w - 2)}╯", stream=stream))
    return "\n".join(lines)


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


class _CLITraceHook:
    """Streams Hermes-style agent-loop events (LLM iterations & tool calls) to stderr."""

    def __init__(self, *, enabled: bool = True, stream: TextIO | None = None) -> None:
        self.enabled = enabled
        self._stream = stream

    def _emit(self, line: str) -> None:
        if not self.enabled:
            return
        out = self._stream or sys.stderr
        print(line, file=out, flush=True)

    def pre_llm_call(self, messages: list[dict[str, Any]], context: dict[str, Any]) -> None:
        del messages
        out = self._stream or sys.stderr
        gutter = _c(_DIM, "  │", stream=out)
        body = _c(_DIM, f"⋯ iter {context.get('iteration', '?')} · thinking...", stream=out)
        self._emit(f"{gutter} {body}")

    def pre_tool_call(self, tool_name: str, args: dict[str, Any], context: dict[str, Any]) -> None:
        del context
        out = self._stream or sys.stderr
        preview = json.dumps(args, ensure_ascii=False)
        if len(preview) > 100:
            preview = preview[:97] + "..."
        gutter = _c(_DIM, "  │", stream=out)
        name_txt = _c(_AMBER, tool_name, stream=out)
        args_txt = _c(_DIM, f"({preview})", stream=out)
        self._emit(f"{gutter} ⚙ {name_txt}{args_txt}")

    def post_tool_call(
        self, tool_name: str, args: dict[str, Any], result: str, context: dict[str, Any]
    ) -> None:
        del args, context
        out = self._stream or sys.stderr
        lower = result.lower()
        if '"blocked": true' in lower:
            status, icon, col = "blocked", "⊘", _YELLOW
        elif '"success": false' in lower:
            status, icon, col = "err", "✗", _RED
        else:
            status, icon, col = "ok", "✓", _GREEN
        one_line = " ".join(result.split())
        if len(one_line) > 110:
            one_line = one_line[:107] + "..."
        gutter = _c(_DIM, "  │", stream=out)
        badge = _c(col, f"{icon} {tool_name} · {status}:", stream=out)
        detail = _c(_DIM, one_line, stream=out)
        self._emit(f"{gutter} {badge} {detail}")


def _make_outside_confirm(workspace_dir: Path) -> Callable[[Path], bool]:
    def _confirm(target: Path) -> bool:
        try:
            ans = input(
                f"Allow write outside workspace ({workspace_dir}): {target}? [y/N]: "
            )
        except (EOFError, KeyboardInterrupt):
            return False
        return ans.strip().lower() in ("y", "yes")

    return _confirm


def _handle_repl_command(
    line: str, agent: AgentCore, trace_hook: _CLITraceHook | None = None
) -> bool:
    """Handle interactive slash command; returns False to exit REPL."""
    parts = line.strip().split(maxsplit=2)
    cmd = parts[0].lower()
    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/status":
        _print_json(
            {
                "session_id": agent.session_id,
                "model": agent.config.llm.model,
                "workspace": str(agent.workspace_dir) if agent.workspace_dir else None,
                "son_home": str(get_son_home()),
                "tainted": agent.context_tainted,
                "trace": trace_hook.enabled if trace_hook is not None else False,
                "pending_approvals": len(agent.approval_queue.list_pending()),
            }
        )
        return True
    if cmd == "/memory":
        _print_json(
            {
                "son_home": str(get_son_home()),
                "user": agent.memory.soft.list_entries("user"),
                "memory": agent.memory.soft.list_entries("memory"),
                "clinical_facts": agent.memory.clinical.get_facts(),
                "pending_approvals": len(agent.approval_queue.list_pending()),
            }
        )
        return True
    if cmd == "/workspace":
        _print_json(
            {
                "workspace": str(agent.workspace_dir) if agent.workspace_dir else None,
                "son_home": str(get_son_home()),
            }
        )
        return True
    if cmd == "/trace" and trace_hook is not None:
        if len(parts) >= 2 and parts[1].lower() in ("on", "off"):
            trace_hook.enabled = parts[1].lower() == "on"
        else:
            trace_hook.enabled = not trace_hook.enabled
        print(f"trace={'on' if trace_hook.enabled else 'off'}")
        return True
    if cmd == "/approvals":
        pending = agent.approval_queue.list_pending()
        _print_json(
            [{"item_id": p.item_id, "kind": p.kind, "summary": p.summary} for p in pending]
        )
        return True
    if cmd == "/approve" and len(parts) >= 2:
        res = agent.memory.approve_clinical(parts[1], confirmed_by="cli_owner")
        _print_json(res)
        return True
    if cmd == "/deny" and len(parts) >= 2:
        reason = parts[2] if len(parts) > 2 else "denied_by_owner"
        item = agent.approval_queue.reject(parts[1], reason=reason, rejected_by="cli_owner")
        _print_json({"rejected": item.item_id, "reason": item.reason})
        return True
    print(
        f"Unknown command: {cmd}. Available: "
        "/status /memory /workspace /trace /approvals /approve <id> /deny <id> /exit"
    )
    return True


def _print_turn_summary(
    agent: AgentCore,
    result: Any,
    *,
    show_trace: bool,
    use_frame: bool = False,
) -> None:
    if show_trace:
        for line in agent.memory_manager.describe_recall():
            print(f"{_c(_DIM, '  │', stream=sys.stderr)} {line}", file=sys.stderr, flush=True)

    tokens = int(result.usage.get("total_tokens", 0))
    taint_part = " · tainted" if result.tainted else ""
    meta = f"iter {result.iterations} · tools {result.tool_calls_count} · {tokens:,} tok{taint_part}"

    if use_frame:
        w = _panel_width()
        top_lbl = " Doctor "
        top_fill = max(0, (w - 2) - 1 - len(top_lbl))
        bot_lbl = f" {meta} "
        bot_fill = max(0, (w - 2) - 1 - len(bot_lbl))
        print(_c(_AMBER, f"\n╭─{top_lbl}{'─' * top_fill}╮"))
        print(result.final_response)
        print(_c(_AMBER, f"╰─") + _c(_DIM, bot_lbl) + _c(_AMBER, f"{'─' * bot_fill}╯"))
        return

    print(result.final_response)
    if show_trace:
        print(f"{_c(_DIM, '  │', stream=sys.stderr)} {_c(_DIM, meta, stream=sys.stderr)}", file=sys.stderr, flush=True)


def _cmd_chat(cfg: SonConfig, *, workspace_dir: Path, trace: bool = True) -> int:
    with AgentCore(
        cfg,
        workspace_dir=workspace_dir,
        confirm_outside_write=_make_outside_confirm(workspace_dir),
    ) as agent:
        trace_hook = _CLITraceHook(enabled=trace)
        agent.hook_bus.register_model_hook(trace_hook)
        agent.hook_bus.register_tool_middleware(trace_hook)
        print(_render_banner(agent, workspace_dir, trace))
        prompt_str = _c(_GOLD + _BOLD, "\ndoctor ❯ ")
        while True:
            try:
                line = input(prompt_str).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.startswith("/"):
                if not _handle_repl_command(line, agent, trace_hook):
                    break
                continue
            result = agent.run_turn(line)
            _print_turn_summary(agent, result, show_trace=trace_hook.enabled, use_frame=True)
    return 0


def _cmd_mcp_test(cfg: SonConfig) -> int:
    if not cfg.mcp_servers:
        print("No mcp_servers configured.")
        return 0
    report: dict[str, object] = {}
    for name, srv_cfg in cfg.mcp_servers.items():
        if not srv_cfg.enabled:
            report[name] = {"enabled": False}
            continue
        with client_from_config(srv_cfg) as client:
            tools = client.list_tools()
            report[name] = {
                "enabled": True,
                "tools": [
                    {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    for t in tools
                ],
            }
    _print_json(report)
    return 0


def _cmd_memory(cfg: SonConfig, action: str, item_id: str | None = None) -> int:
    queue = WriteApprovalQueue()
    mem = DualZoneMemory(config=cfg.memory, approval_queue=queue)
    if action == "status":
        _print_json(
            {
                "provider": cfg.memory.provider,
                "health": mem.health(),
                "pending_approvals": [
                    {"item_id": i.item_id, "kind": i.kind, "summary": i.summary}
                    for i in queue.list_pending()
                ],
                "clinical_facts": mem.clinical.get_facts(),
            }
        )
        return 0
    if action == "approve":
        if not item_id:
            print("Missing item_id for memory approve", file=sys.stderr)
            return 2
        _print_json(mem.approve_clinical(item_id, confirmed_by="cli_owner"))
        return 0
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doctor", description="Doctor (SCP-079) medical companion CLI")
    parser.add_argument("-q", "--query", help="Run a single query and print response")
    parser.add_argument("--config", help="Path to YAML config file")
    parser.add_argument("--workspace", help="Workspace directory for file ops (defaults to cwd)")
    parser.add_argument("--no-trace", action="store_true", help="Hide live agent_loop trace output")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("chat", help="Start interactive chat REPL")

    mcp_p = sub.add_parser("mcp", help="MCP server utilities")
    mcp_sub = mcp_p.add_subparsers(dest="mcp_action")
    mcp_sub.add_parser("test", help="Connect configured MCP servers and list tool schemas")

    mem_p = sub.add_parser("memory", help="Dual-zone memory & approval commands")
    mem_sub = mem_p.add_subparsers(dest="mem_action")
    mem_sub.add_parser("status", help="Show memory & pending approval status")
    mem_app = mem_sub.add_parser("approve", help="Approve a staged clinical_facts write")
    mem_app.add_argument("item_id")

    cron_p = sub.add_parser("cron", help="Cron reminder commands")
    cron_sub = cron_p.add_subparsers(dest="cron_action")
    cron_sub.add_parser("list", help="List scheduled cron jobs")

    rag_p = sub.add_parser("rag", help="Clinical RAG corpus ingestion commands")
    rag_sub = rag_p.add_subparsers(dest="rag_action")
    rag_ing = rag_sub.add_parser("ingest", help="Ingest medical corpus into SQLite store")
    rag_ing.add_argument("path", help="Corpus file or directory (.jsonl/.json/.md/.txt)")
    rag_ing.add_argument("--db", required=True, help="Target SQLite DB path")
    rag_ing.add_argument("--specialty", default="general")

    synth_p = sub.add_parser("synth", help="Closed-loop synthesis & export utilities")
    synth_sub = synth_p.add_subparsers(dest="synth_action")
    synth_exp = synth_sub.add_parser("export", help="Filter and export trajectories from checkpoint.jsonl")
    synth_exp.add_argument("input", help="checkpoint.jsonl path")
    synth_exp.add_argument("--output", required=True, help="Output directory")
    synth_exp.add_argument("--sft-threshold", type=float, default=0.6)
    synth_exp.add_argument("--strict-citations", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _enable_windows_console()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = load_config(args.config)
    workspace_dir = Path(args.workspace).expanduser().resolve() if args.workspace else Path.cwd().resolve()
    show_trace = not bool(args.no_trace)

    if args.query:
        with AgentCore(cfg, workspace_dir=workspace_dir) as agent:
            trace_hook = _CLITraceHook(enabled=show_trace)
            agent.hook_bus.register_model_hook(trace_hook)
            agent.hook_bus.register_tool_middleware(trace_hook)
            res = agent.run_turn(args.query)
            _print_turn_summary(agent, res, show_trace=show_trace)
        return 0
    if args.command == "chat":
        return _cmd_chat(cfg, workspace_dir=workspace_dir, trace=show_trace)
    if args.command == "mcp" and args.mcp_action == "test":
        return _cmd_mcp_test(cfg)
    if args.command == "memory":
        return _cmd_memory(cfg, args.mem_action or "status", getattr(args, "item_id", None))
    if args.command == "cron" and args.cron_action == "list":
        jobs = CronJobStore().list_jobs()
        _print_json([j.to_dict() for j in jobs])
        return 0
    if args.command == "rag" and args.rag_action == "ingest":
        from mcp_servers.clinical_rag import PersistentClinicalStore, ingest_path

        chunks = ingest_path(args.path, specialty=args.specialty)
        with PersistentClinicalStore(args.db) as store:
            inserted = store.upsert_chunks(chunks)
            _print_json(
                {
                    "ingested": inserted,
                    "total_chunks": store.count_chunks(),
                    "specialties": store.list_specialties(),
                    "db": str(store.db_path),
                }
            )
        return 0
    if args.command == "synth":
        if args.synth_action == "export":
            from pipelines.export_trajectories import evaluate_and_export, load_records_from_checkpoint

            records = load_records_from_checkpoint(args.input)
            stats = evaluate_and_export(
                records,
                args.output,
                sft_threshold=args.sft_threshold,
                strict_citations=args.strict_citations,
            )
            _print_json(stats.to_dict())
            return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
