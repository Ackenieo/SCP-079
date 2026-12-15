# 陈洪明我儿子之superdoctor (SCP-079 Clean-Room Core)

A clean-room personal medical companion core with an isolated closed-loop clinical data synthesis runner:

1. **Medical Companion Core (`src/son/`)** — An evolving personal medical companion with dual-zone memory (`soft_persona` vs HITL-confirmed `clinical_facts`), IM gateway adapters, CDP/Camofox browser automation, TTS/STT speech, Cron reminders, and a zero-overhead `HookBus` reservation layer for future security guardrails.
2. **Ephemeral Synthesis Pipeline (`pipelines/run_closed_loop.py`)** — Drives the 5-stage closed-loop clinical data synthesis & 4-layer cleaning pipeline (*Initial Inquiry → RAG / Search → Evidence Check → Targeted Follow-up → Structured Convergence*) by binding each case to an `ephemeral_case_home` and restricting `enabled_toolsets` to `("medical_loop",)`.

---

## Architecture Overview

```text
son/
├── config.example.yaml          # Runtime profile, OpenAI-compat LLM, MCP, backends
├── .env.example                 # Secrets only
├── commit.md                    # Atomic milestone commit ledger (pre-git)
├── src/son/
│   ├── config.py                # Frozen Pydantic v2 config & loader
│   ├── paths.py                 # ContextVar HomeScope + ephemeral_case_home
│   ├── hooks.py                 # ModelHook / ToolMiddleware / GatewayHook + HookBus
│   ├── llm.py                   # Pure httpx OpenAI-compatible client
│   ├── state.py                 # SQLite + FTS5 + hash-chained audit_events
│   ├── approval.py              # Instruction-injection scanner & WriteApprovalQueue
│   ├── memory.py                # DualZoneMemory (soft_persona + ATK-06 guarded clinical_facts)
│   ├── skills.py                # Markdown+YAML skills & SkillCurator
│   ├── agent/                   # Full modular AgentCore package:
│   │   ├── core.py              #   AgentCore orchestrator (frozen prompt + taint tracking + delegate_task)
│   │   ├── turn_phases.py       #   Preflight, assembly, failover, response check, parallel tool round, finalize
│   │   ├── budget.py            #   IterationBudget (refund + grace call), Deadline, Interrupt/Steer, ESTOP
│   │   ├── errors.py            #   FailoverReason taxonomy & classify_error recovery hints
│   │   ├── credentials.py       #   ContextVar SecretScope, CredentialPool, FallbackRouter
│   │   ├── transport.py         #   ChatCompletionsTransport (SSE streaming + non-stream + <think> scrubber)
│   │   ├── prompt_builder.py    #   PromptAssembler, workspace context files, SubdirectoryHintCollector
│   │   ├── prompt_cache.py      #   blake2b-16 request_pieces, diverged_at, PromptCacheTracker
│   │   ├── context_engine.py    #   transcript repair, Stage 1 zero-LLM pruning, Stage 2 ContextCompressor
│   │   ├── guardrails.py        #   ToolLoopGuardrail (cycle detect, stubbing, loop caps), Repetition, Empty
│   │   ├── redaction.py         #   Secret/PHI redaction & FileSafetyGuard
│   │   ├── checkpoints.py       #   Pre-write file snapshots & rollback
│   │   ├── verify.py            #   VerificationRunner & bounded VerificationStopGate
│   │   ├── auxiliary.py         #   AuxiliaryClient (circuit breaker, JSON retry, title gen)
│   │   ├── telemetry.py         #   UsageAccounting, UsageGauge, privacy-safe TelemetryEmitter
│   │   ├── subagents.py         #   Depth-bounded parallel SubagentManager
│   │   └── voice_route.py       #   VoiceTurnRouter (STT -> AgentCore -> TTS)
│   ├── cli.py                   # Minimal CLI (`son -q`, `son chat`, `son mcp test`, `son memory`, `son cron`)
│   ├── backends/                # local, docker, modal, daytona, ssh
│   ├── tools/                   # Domain-partitioned tool packages:
│   │   ├── registry.py          #   ToolRegistry, validation, arg coercion, spill storage
│   │   ├── toolsets.py          #   Mode-isolated toolset bundles (medical_loop/data_clean/companion/sec_ops)
│   │   ├── builtins.py          #   Central discover_builtin_tools orchestrator
│   │   ├── arg_coercion.py      #   Stringified arg coercion & provider-safe schema sanitization
│   │   ├── output_limits.py     #   ANSI stripping & oversized tool-output spill storage
│   │   ├── deferral.py          #   DeferredToolCatalog (tool_search / tool_describe)
│   │   ├── file_ops/            #   read_file, write_file, 3-tier fuzzy patch_file, search_files, ReadTracker
│   │   ├── terminal/            #   shell_exec + ring-buffered ProcessRegistry (process_manage)
│   │   ├── code_exec/           #   Env-scrubbed SandboxedCodeKernel (execute_code)
│   │   ├── mcp/                 #   Native MCPClient/Manager + ATK-04 docstring scan + ATK-05 schema hash lock
│   │   ├── connectors/          #   Contract state-machine, gateway client, portal policy, catalog, PEP 562 facade
│   │   ├── memory/              #   memory_manage, clinical_facts_propose, session_search
│   │   ├── skills/              #   AST/lint audited skills hub & SkillProvenanceLock
│   │   └── workflow/            #   todo_manage, clarify, vision_analyze
│   ├── gateway/                 # SessionTurnGuard + Telegram/Discord/Slack/WeChat/Feishu adapters
│   ├── browser/                 # CDP / Camofox BrowserSessionManager
│   ├── speech/                  # OpenAI-compat & Piper/Whisper TTS/STT
│   └── cron/                    # Pure-Python 5-field matcher, CronJobStore, CronScheduler
├── mcp_servers/
│   ├── protocol.py              # JSON-RPC 2.0 MCPServer (stdio & in-process)
│   ├── clinical_rag/            # Chunker, OpenAI-compat Embedder/Reranker, SQLite float32 PersistentClinicalStore
│   ├── clinical_rag_server.py   # Hybrid BM25 + Dense + RRF + Reranker MCP (`search`, `get_chunk`, `stats`)
│   └── web_search_server.py     # Multi-provider search (SearXNG/Tavily/Brave/DDG), TTL cache, rate limit, page fetcher
└── pipelines/
    ├── dataset.py               # Native & MedCaseReasoning JSONL loader, deduplication, deterministic sharding
    ├── patient_simulator.py     # Information-masking standardized patient with anti-leakage & disclosure ledger
    ├── run_closed_loop.py       # Concurrent resumable 5-stage Teacher + Patient runner (`--workers`, `--resume`, `--max-cost-usd`)
    └── export_trajectories.py   # 4-layer filter, citation faithfulness verifier, ClinicalJudge & PHI redaction exporter
```

---

## Key Invariants

- **Prompt-Cache Prefix Stability**: `AgentCore.frozen_system_prompt` is assembled once at session start and never mutated mid-session.
- **Ephemeral Batch Synthesis Isolation**:
  - `pipelines/run_closed_loop.py` creates an isolated `ephemeral_case_home(run_id, case_id)` per clinical case, disables skill evolution/curation, and limits toolsets to `("medical_loop",)`.
- **ATK-06 Clinical Memory Protection**:
  - Soft preferences (`MEMORY.md` / `USER.md`) support self-evolution while intercepting clinical entities and instruction-injection attempts.
  - Hard clinical facts (`CLINICAL_FACTS.json`) cannot be written directly by agent tools: tainted contexts (after reading RAG/web/browser/MCP outputs) are hard-blocked from auto-staging, and clean proposals require explicit owner confirmation via `WriteApprovalQueue` with SHA-256 hash chaining.

---

## Quickstart

Run the full test suite (no external packages beyond `httpx`, `pyyaml`, `pydantic`, `pytest`):

```powershell
$env:PYTHONPATH = "D:\AAAWORK\son\src;D:\AAAWORK\son"
pytest D:\AAAWORK\son\tests -v
```

Run a one-shot CLI query, ingest clinical knowledge, or run the closed-loop synthesis pipeline:

```powershell
python -m son.cli --config config.example.yaml -q "Hello"
python -m son.cli --config config.example.yaml memory status

# Track 1: Ingest corpus & run closed-loop data synthesis
python -m son.cli rag ingest ./corpus --db ./data/clinical_rag.db
python -m son.cli synth sample ./data/cases.jsonl
python -m pipelines.run_closed_loop --cases ./data/cases.jsonl --output ./data/synth_run --workers 4 --resume
python -m son.cli synth export ./data/synth_run/checkpoint.jsonl --output ./data/exported --strict-citations
```
