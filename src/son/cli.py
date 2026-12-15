"""Minimal CLI entrypoint (`son -q`, `son chat`, `son mcp test`, `son memory`, `son cron`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from son.agent import AgentCore
from son.approval import WriteApprovalQueue
from son.config import RuntimeMode, SonConfig, load_config
from son.cron.scheduler import CronJobStore
from son.memory import DualZoneMemory
from son.tools.mcp_client import client_from_config


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _handle_repl_command(line: str, agent: AgentCore) -> bool:
    """Handle interactive slash command; returns False to exit REPL."""
    parts = line.strip().split(maxsplit=2)
    cmd = parts[0].lower()
    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/status":
        _print_json(
            {
                "mode": agent.mode,
                "session_id": agent.session_id,
                "model": agent.config.llm.model,
                "tainted": agent.context_tainted,
                "pending_approvals": len(agent.approval_queue.list_pending()),
            }
        )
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
    if cmd == "/mode":
        print(f"Current mode: {agent.mode}")
        return True
    print(f"Unknown command: {cmd}. Available: /status /approvals /approve <id> /deny <id> /mode /exit")
    return True


def _cmd_chat(cfg: SonConfig) -> int:
    with AgentCore(cfg) as agent:
        print(f"son chat ready (mode={agent.mode}, session={agent.session_id}). Type /exit to quit.")
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.startswith("/"):
                if not _handle_repl_command(line, agent):
                    break
                continue
            result = agent.run_turn(line)
            print(result.final_response)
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
    mem = DualZoneMemory(mode=cfg.runtime.mode, config=cfg.memory, approval_queue=queue)
    if action == "status":
        _print_json(
            {
                "mode": cfg.runtime.mode,
                "enabled": mem.enabled,
                "provider": cfg.memory.provider,
                "health": mem.health(),
                "pending_approvals": [
                    {"item_id": i.item_id, "kind": i.kind, "summary": i.summary}
                    for i in queue.list_pending()
                ],
                "clinical_facts": mem.clinical.get_facts() if mem.enabled else {},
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
    parser = argparse.ArgumentParser(prog="son", description="SCP-079 / son agent CLI")
    parser.add_argument("-q", "--query", help="Run a single query and print response")
    parser.add_argument("--config", help="Path to YAML config file")
    parser.add_argument("--mode", choices=("companion", "data_synth"), help="Override runtime.mode")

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
    synth_samp = synth_sub.add_parser("sample", help="Write built-in sample clinical cases JSONL")
    synth_samp.add_argument("output", help="Output JSONL path")
    synth_exp = synth_sub.add_parser("export", help="Filter and export trajectories from checkpoint.jsonl")
    synth_exp.add_argument("input", help="checkpoint.jsonl path")
    synth_exp.add_argument("--output", required=True, help="Output directory")
    synth_exp.add_argument("--sft-threshold", type=float, default=0.6)
    synth_exp.add_argument("--strict-citations", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    mode_override: RuntimeMode | None = args.mode
    cfg = load_config(args.config, mode_override=mode_override)

    if args.query:
        with AgentCore(cfg) as agent:
            res = agent.run_turn(args.query)
            print(res.final_response)
        return 0
    if args.command == "chat":
        return _cmd_chat(cfg)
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
        if args.synth_action == "sample":
            from pipelines.dataset import write_sample_cases_jsonl

            count = write_sample_cases_jsonl(args.output)
            _print_json({"written": count, "path": args.output})
            return 0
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
