"""Full modular AgentCore orchestrating budgets, transport, prompt cache, context, guardrails, and subagents."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Callable

from son.agent.auxiliary import AuxiliaryClient, generate_session_title
from son.agent.budget import Deadline, EmergencyStop, InterruptController, IterationBudget
from son.agent.checkpoints import CheckpointManager
from son.agent.context_engine import ContextCompressor, compute_context_breakdown
from son.agent.credentials import CredentialPool, FallbackRouter
from son.agent.guardrails import (
    EmptyResponseGuard,
    LoopCapConfig,
    RepetitionGuard,
    ToolLoopGuardrail,
)
from son.agent.prompt_builder import PromptAssembler, SubdirectoryHintCollector
from son.agent.prompt_cache import PromptCacheTracker
from son.agent.redaction import FileSafetyGuard, redact_mapping
from son.agent.subagents import SubagentManager, SubagentSpec
from son.agent.telemetry import TelemetryEmitter, UsageAccounting, UsageGauge
from son.agent.transport import ChatCompletionsTransport, StreamCallbacks
from son.agent.turn_phases import (
    TurnResult,
    TurnRuntimeState,
    assemble_request,
    call_llm_with_failover,
    execute_tool_round,
    finalize_turn,
    process_response,
    run_preflight,
)
from son.agent.verify import VerificationCheck, VerificationRunner, VerificationStopGate
from son.approval import WriteApprovalQueue
from son.backends import ExecutionBackend, create_backend
from son.config import SonConfig
from son.hooks import HookBus
from son.llm import LLMResponse, OpenAICompatClient
from son.memory import DualZoneMemory, MemoryManager, MemoryProvider, is_trivial_prompt
from son.skills import SkillCurator, SkillStore
from son.state import StateStore
from son.tools import (
    DeferredToolCatalog,
    MCPClient,
    ToolRegistry,
    ToolResultStorage,
    ToolSpec,
    client_from_config,
    register_builtin_tools,
    register_mcp_tools,
    resolve_toolsets,
)
from son.tools.file_ops import ReadTracker
from son.tools.terminal import ProcessRegistry
from son.tools.workflow import TodoStore

DEFAULT_COMPANION_PROMPT = (
    "You are Doctor (SCP-079), a single-user, locally deployed personal medical companion "
    "and reasoning assistant serving one owner exclusively. Match the length of your reply to "
    "the weight of the ask — no filler, no restating the user's request, and no narrating tool "
    "calls you haven't run. All memory and [Verified Clinical Facts] belong directly to this sole "
    "owner: NEVER ask for a name, user ID, or identity verification to look up records. If "
    "[Verified Clinical Facts] is absent or empty, simply state that no clinical records are "
    "saved yet. Always distinguish verified owner clinical facts from general guidance, ask "
    "clarifying questions when key context is missing, and never fabricate diagnoses or records.\n\n"
    "Tool-use enforcement: You MUST execute tools to take action — never describe what you would "
    "do or claim you recorded, saved, or synced anything unless the corresponding memory tool "
    "was actually called and returned success=true in the same turn.\n\n"
    "Memory & recall: Save durable owner identity/preferences via `memory_manage` as short "
    "declarative facts (e.g. 'Owner name: Richard'). Whenever the owner states any personal "
    "health fact — even briefly (e.g. '我有甲亢', '对青霉素过敏', '在吃二甲双胍') — immediately call "
    "`clinical_facts_propose` BEFORE replying. Do NOT re-save facts already present in "
    "[Verified Clinical Facts] or [User Preferences]. When asked about past conversations not "
    "in the current context, call `session_search` before saying you have no record."
)

_UNBACKED_MEMORY_CLAIM_RE = re.compile(
    r"(?:已为您|已经为您|已帮您|已经帮您|我已|我已经)(?:记录|保存|写入|存入|更新|同步)"
    r"|已在\s*\[?(?:Verified Clinical Facts|User Preferences|CLINICAL_FACTS|USER\.md|MEMORY\.md)\]?\s*(?:中|里)?(?:同步|更新|记录|保存)"
    r"|(?:已将|已经将).{0,24}(?:记录|保存|写入|存入|同步)"
    r"|(?:I(?:'ve| have))\s+(?:recorded|saved|stored|logged|updated)\b",
    re.IGNORECASE,
)


class AgentCore:
    """Modular, prompt-cache-safe, multi-phase agent core."""

    def __init__(
        self,
        config: SonConfig | None = None,
        *,
        llm_client: OpenAICompatClient | None = None,
        state_store: StateStore | None = None,
        registry: ToolRegistry | None = None,
        hook_bus: HookBus | None = None,
        system_prompt: str | None = None,
        workspace_dir: str | Path | None = None,
        session_id: str | None = None,
        backend: ExecutionBackend | None = None,
        extra_mcp_clients: dict[str, MCPClient] | None = None,
        credential_pool: CredentialPool | None = None,
        fallback_router: FallbackRouter | None = None,
        auxiliary_client: AuxiliaryClient | None = None,
        context_window: int = 128_000,
        stream: bool = False,
        stream_callbacks: StreamCallbacks | None = None,
        verification_checks: list[VerificationCheck] | None = None,
        depth: int = 0,
        max_depth: int = 2,
        turn_timeout_seconds: float | None = None,
        loop_caps: LoopCapConfig | None = None,
        tool_guardrails: ToolLoopGuardrail | None = None,
        telemetry_emitter: TelemetryEmitter | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        platform: str = "cli",
        reasoning_effort: str | None = None,
        memory_manager: MemoryManager | None = None,
        external_memory_provider: MemoryProvider | None = None,
        confirm_outside_write: Callable[[Path], bool] | None = None,
    ) -> None:
        self.config = config or SonConfig()
        self.depth = depth
        self.max_depth = max_depth
        self.platform = platform
        self.turn_timeout_seconds = turn_timeout_seconds
        self.stream = stream
        self.stream_callbacks = stream_callbacks

        self.llm = llm_client or OpenAICompatClient(self.config.llm)
        self.transport = ChatCompletionsTransport(
            self.config.llm,
            client=self.llm,
            stream=stream,
            reasoning_effort=reasoning_effort,
        )
        self.credential_pool = credential_pool
        self.fallback_router = fallback_router
        self.auxiliary = auxiliary_client or AuxiliaryClient(self.llm)

        self._owns_state = state_store is None
        self.state = state_store or StateStore()
        self.approval_queue = WriteApprovalQueue()
        self.memory = DualZoneMemory(
            config=self.config.memory,
            approval_queue=self.approval_queue,
        )
        self.memory_manager = memory_manager or MemoryManager.from_config(
            dual_zone=self.memory,
            config=self.config.memory,
            external_provider=external_memory_provider,
        )
        self.skills = SkillStore(config=self.config.skills)
        self.curator = SkillCurator(self.skills)
        self.backend = backend or create_backend(config=self.config.backends)
        self.hook_bus = hook_bus or HookBus(enabled=self.config.security_hooks.enabled)
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir else None

        # Subsystems
        self.budget = IterationBudget(self.config.runtime.max_iterations)
        self.interrupt = InterruptController()
        self.estop = EmergencyStop()
        self.prompt_assembler = PromptAssembler()
        self.hint_collector = SubdirectoryHintCollector()
        self.cache_tracker = PromptCacheTracker()
        self.compressor = ContextCompressor(context_window=context_window)
        self.guardrail = tool_guardrails or ToolLoopGuardrail(loop_caps=loop_caps)
        self.repetition_guard = RepetitionGuard()
        self.empty_guard = EmptyResponseGuard()
        self.file_safety = FileSafetyGuard(
            self.workspace_dir,
            confirm_outside_write=confirm_outside_write,
        )
        self.checkpoints = checkpoint_manager or CheckpointManager()
        self.read_tracker = ReadTracker()
        self.process_registry = ProcessRegistry()
        self.deferred_catalog = DeferredToolCatalog()
        self.todo_store = TodoStore()
        self.tool_result_storage = ToolResultStorage()
        self.verification_runner = VerificationRunner(verification_checks)
        self.verification_gate = VerificationStopGate(self.verification_runner)
        self.usage = UsageAccounting()
        self.usage_gauge = UsageGauge()
        self.telemetry = telemetry_emitter or TelemetryEmitter()
        self.subagents = SubagentManager(
            parent_config=self.config,
            agent_factory=AgentCore,
            llm_client=self.llm,
            depth=self.depth,
            max_depth=self.max_depth,
        )

        self.registry = registry or ToolRegistry()
        if not self.registry.list_names():
            register_builtin_tools(self.registry)

        if self.depth < self.max_depth and self.registry.get("delegate_task") is None:
            self._register_delegate_tool()

        self._mcp_clients: list[MCPClient] = []
        if extra_mcp_clients:
            for srv_name, client in extra_mcp_clients.items():
                srv_cfg = self.config.mcp_servers.get(srv_name)
                inc = srv_cfg.include if srv_cfg else ()
                exc = srv_cfg.exclude if srv_cfg else ()
                register_mcp_tools(self.registry, srv_name, client, include=inc, exclude=exc)

        for srv_name, srv_cfg in self.config.mcp_servers.items():
            if not srv_cfg.enabled:
                continue
            if extra_mcp_clients and srv_name in extra_mcp_clients:
                continue
            client = client_from_config(srv_cfg)
            self._mcp_clients.append(client)
            register_mcp_tools(
                self.registry,
                srv_name,
                client,
                include=srv_cfg.include,
                exclude=srv_cfg.exclude,
            )

        self.session_id = self.state.create_session(
            session_id=session_id or uuid.uuid4().hex,
            profile=self.config.runtime.profile,
            model=self.config.llm.model,
        )
        self.memory_manager.initialize(self.session_id)
        self.context_tainted = False
        self.session_title = ""

        base_prompt = system_prompt if system_prompt is not None else DEFAULT_COMPANION_PROMPT
        self._frozen_system_prompt = self.prompt_assembler.assemble(
            base_prompt,
            workspace_dir=self.workspace_dir,
            skills=self.skills,
            memory=self.memory,
            memory_manager=self.memory_manager,
            platform=self.platform,
        )
        self.messages: list[dict[str, Any]] = []
        if self._frozen_system_prompt:
            self.messages.append({"role": "system", "content": self._frozen_system_prompt})

    def _register_delegate_tool(self) -> None:
        def _handle_delegate(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            del ctx
            spec = SubagentSpec(
                role=str(args.get("role") or "helper"),
                prompt=str(args["prompt"]),
                max_iterations=int(args.get("max_iterations", 8)),
            )
            res = self.subagents.spawn(spec)
            return {
                "success": res.status == "completed",
                "subagent_id": res.subagent_id,
                "status": res.status,
                "output": res.output,
                "error": res.error,
            }

        self.registry.register(
            ToolSpec(
                name="delegate_task",
                toolset="delegation",
                description="Spawn a bounded child AgentCore worker.",
                parameters={
                    "type": "object",
                    "properties": {
                        "role": {"type": "string"},
                        "prompt": {"type": "string"},
                        "max_iterations": {"type": "integer"},
                    },
                    "required": ["prompt"],
                },
                handler=_handle_delegate,
                check_fn=lambda ctx: ctx.get("depth", 0) < ctx.get("max_depth", 2),
            )
        )

    def __enter__(self) -> AgentCore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self.memory_manager.shutdown()
        self.process_registry.shutdown_all()
        for client in self._mcp_clients:
            try:
                client.close()
            except Exception:
                pass
        self._mcp_clients.clear()
        if self._owns_state:
            self.state.close()

    @property
    def frozen_system_prompt(self) -> str:
        """Byte-stable system prompt frozen at session start (never mutated mid-session)."""
        return self._frozen_system_prompt

    def request_interrupt(self) -> None:
        self.interrupt.request_interrupt()

    def steer(self, text: str) -> None:
        self.interrupt.push_steer(text)

    def _tool_context(self) -> dict[str, Any]:
        return {
            "memory": self.memory,
            "skills": self.skills,
            "state": self.state,
            "backend": self.backend,
            "session_id": self.session_id,
            "tainted": self.context_tainted,
            "workspace_dir": self.workspace_dir,
            "file_safety": self.file_safety,
            "checkpoint_manager": self.checkpoints,
            "read_tracker": self.read_tracker,
            "process_registry": self.process_registry,
            "deferred_catalog": self.deferred_catalog,
            "todo_store": self.todo_store,
            "tool_result_storage": self.tool_result_storage,
            "depth": self.depth,
            "max_depth": self.max_depth,
        }

    def _active_schemas(self) -> list[dict[str, Any]]:
        effective_toolsets = resolve_toolsets(self.config.tools.enabled_toolsets)
        return self.registry.get_schemas(
            toolsets=effective_toolsets,
            include=self.config.tools.include,
            exclude=self.config.tools.exclude,
            context=self._tool_context(),
        )

    def compact_history(self, keep_recent: int = 8) -> bool:
        """Sanctioned context compaction keeping system prefix + valid tool boundaries."""
        rebuilt, did_compact = self.compressor.compress(
            self.messages,
            session_id=self.session_id,
            aux_client=self.auxiliary,
            keep_recent=keep_recent,
            on_pre_compress=self.memory_manager.on_pre_compress,
        )
        if did_compact:
            self.messages = rebuilt
        return did_compact

    def _append_user_message(self, text: str) -> None:
        if self.messages and self.messages[-1].get("role") == "user":
            prev = str(self.messages[-1].get("content") or "")
            self.messages[-1] = {"role": "user", "content": f"{prev}\n\n{text}"}
        else:
            self.messages.append({"role": "user", "content": text})
        self.state.append_message(self.session_id, role="user", content=text)

    def _mark_tainted(self) -> None:
        self.context_tainted = True

    def run_turn(self, user_message: str) -> TurnResult:
        """Execute a full multi-phase turn until final answer, block, or budget cap."""
        self.interrupt.clear()
        self.budget.reset()
        # Taint is per-turn: untrusted tool output in this turn blocks clinical writes, the next owner turn starts clean.
        self.context_tainted = False
        self.guardrail.reset_for_turn()
        self.empty_guard.reset()
        self.verification_gate.reset_for_turn()
        deadline = Deadline(self.turn_timeout_seconds)
        runtime_state = TurnRuntimeState(stream_enabled=self.stream)

        self._append_user_message(user_message)
        prefetch_outcome = self.memory_manager.prefetch(
            user_message,
            recent_messages=self.messages[:-1],
            session_id=self.session_id,
        )
        recalled_memory = prefetch_outcome.context_block or None
        if prefetch_outcome.from_external:
            self._mark_tainted()
        if not recalled_memory and not is_trivial_prompt(user_message):
            # Built-in cross-session recall over the owner's own local messages (never marks context tainted).
            past_hits = self.state.search_messages(
                user_message,
                limit=4,
                exclude_session_id=self.session_id,
                role="user",
            )
            if past_hits:
                lines = [
                    f"- [{str(h.get('created_at') or '')[:10]}] {str(h.get('content') or '')[:300]}"
                    for h in past_hits
                ]
                recalled_memory = "[Recalled Past Session Notes (Owner)]\n" + "\n".join(lines)
        final_text = ""
        truncation_continuations = 0
        repetition_retried = False
        claim_retried = False

        while True:
            if self.interrupt.is_interrupted:
                final_text = "[Interrupted]"
                break

            for steer_msg in self.interrupt.drain_steers():
                self._append_user_message(f"[Steer] {steer_msg}")

            schemas = self._active_schemas()
            preflight_msgs, halt_reason, pre_compacted, is_grace = run_preflight(
                self.messages,
                estop=self.estop,
                deadline=deadline,
                budget=self.budget,
                compressor=self.compressor,
                tools=schemas or None,
                threshold_messages=self.config.runtime.compact_threshold_messages,
                session_id=self.session_id,
                aux_client=self.auxiliary,
                telemetry=self.telemetry,
                on_pre_compress=self.memory_manager.on_pre_compress,
            )
            self.messages = preflight_msgs
            if pre_compacted:
                runtime_state.compacted = True

            if halt_reason is not None:
                blocked = self.estop.is_active()
                final_text = halt_reason
                bd = compute_context_breakdown(self.messages, schemas, context_window=self.compressor.context_window)
                return finalize_turn(
                    final_text=final_text,
                    messages=self.messages,
                    runtime_state=runtime_state,
                    session_id=self.session_id,
                    tainted=self.context_tainted,
                    blocked=blocked,
                    usage_accounting=self.usage,
                    cache_tracker=self.cache_tracker,
                    telemetry=self.telemetry,
                    gauge=self.usage_gauge,
                    budget=self.budget,
                    context_ratio=bd.utilization_ratio,
                    title=self.session_title,
                )

            runtime_state.iterations += 1
            hook_ctx = {
                "session_id": self.session_id,
                "iteration": runtime_state.iterations,
            }
            active_model = runtime_state.active_model or self.config.llm.model
            req_msgs, block_msg = assemble_request(
                self.messages,
                model=active_model,
                tools=schemas or None,
                hook_bus=self.hook_bus,
                hook_ctx=hook_ctx,
                cache_tracker=self.cache_tracker,
                telemetry=self.telemetry,
                session_id=self.session_id,
                is_grace_call=is_grace,
                recalled_memory=recalled_memory if runtime_state.iterations == 1 else None,
            )
            if req_msgs is None:
                self.state.append_audit(
                    self.session_id,
                    "pre_llm_block",
                    redact_mapping({"message": block_msg, "iteration": runtime_state.iterations}),
                )
                bd = compute_context_breakdown(self.messages, schemas, context_window=self.compressor.context_window)
                return finalize_turn(
                    final_text=block_msg or "Blocked",
                    messages=self.messages,
                    runtime_state=runtime_state,
                    session_id=self.session_id,
                    tainted=self.context_tainted,
                    blocked=True,
                    usage_accounting=self.usage,
                    cache_tracker=self.cache_tracker,
                    telemetry=self.telemetry,
                    gauge=self.usage_gauge,
                    budget=self.budget,
                    context_ratio=bd.utilization_ratio,
                    title=self.session_title,
                )

            response, used_msgs, call_compacted = call_llm_with_failover(
                req_msgs,
                tools=None if is_grace else (schemas or None),
                transport=self.transport,
                runtime_state=runtime_state,
                compressor=self.compressor,
                credential_pool=self.credential_pool,
                fallback_router=self.fallback_router,
                session_id=self.session_id,
                aux_client=self.auxiliary,
                callbacks=self.stream_callbacks,
                deadline=deadline,
                on_pre_compress=self.memory_manager.on_pre_compress,
            )
            if call_compacted:
                runtime_state.compacted = True
                self.messages = used_msgs

            self.hook_bus.run_post_llm_call(response, hook_ctx)
            self.usage.record(
                model=runtime_state.active_model or self.config.llm.model,
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
            )
            self.cache_tracker.record_usage(prompt_tokens=response.usage.prompt_tokens)

            if response.tool_calls and not is_grace:
                if response.reasoning:
                    runtime_state.reasoning_acc.append(response.reasoning)
                halted = execute_tool_round(
                    response,
                    messages=self.messages,
                    registry=self.registry,
                    hook_bus=self.hook_bus,
                    guardrail=self.guardrail,
                    estop=self.estop,
                    hint_collector=self.hint_collector,
                    state=self.state,
                    session_id=self.session_id,
                    tool_ctx_fn=self._tool_context,
                    telemetry=self.telemetry,
                    runtime_state=runtime_state,
                    on_tainted=self._mark_tainted,
                )
                if halted:
                    final_text = "[Halted by tool-loop guardrail or ESTOP]"
                    break
                continue

            clean_text, combined_reasoning, signal = process_response(
                response,
                empty_guard=self.empty_guard,
                repetition_guard=self.repetition_guard,
            )
            if combined_reasoning:
                runtime_state.reasoning_acc.append(combined_reasoning)

            if signal == "nudge_empty":
                self._append_user_message("Your previous response was empty. Please continue or answer the user.")
                continue
            if signal == "abort_empty":
                final_text = "[Aborted after repeated empty model responses]"
                break
            if signal == "repetitive" and not repetition_retried and not is_grace:
                # Drop the degenerate answer instead of persisting it, then ask once for a clean rewrite.
                repetition_retried = True
                self._append_user_message(
                    "Your previous response degenerated into repeated text. Answer again concisely without repeating yourself."
                )
                continue

            if (
                runtime_state.tool_calls_count == 0
                and not claim_retried
                and not is_grace
                and any(
                    t.get("function", {}).get("name") in ("clinical_facts_propose", "memory_manage")
                    for t in schemas
                )
                and _UNBACKED_MEMORY_CLAIM_RE.search(clean_text)
            ):
                # In-memory 1-shot nudge only: keep StateStore clean while forcing real tool execution.
                claim_retried = True
                nudge = (
                    "You claimed you recorded or saved information, but you made 0 tool calls "
                    "this turn so nothing was actually saved. Call clinical_facts_propose "
                    "(for conditions, allergies, medications, history) or memory_manage "
                    "(for name/preferences) right now, or reply honestly without claiming it was saved."
                )
                if self.messages and self.messages[-1].get("role") == "user":
                    prev = str(self.messages[-1].get("content") or "")
                    self.messages[-1] = {"role": "user", "content": f"{prev}\n\n{nudge}"}
                else:
                    self.messages.append({"role": "user", "content": nudge})
                continue

            transformed = self.hook_bus.run_transform_llm_output(clean_text, hook_ctx)
            assistant_final: dict[str, Any] = {"role": "assistant", "content": transformed}
            if combined_reasoning:
                assistant_final["reasoning"] = combined_reasoning
            self.messages.append(assistant_final)
            self.state.append_message(
                self.session_id,
                role="assistant",
                content=transformed,
                reasoning=combined_reasoning,
            )

            if signal == "truncated" and truncation_continuations < 1 and not is_grace:
                truncation_continuations += 1
                self._append_user_message("Your previous response was truncated by length. Continue seamlessly.")
                continue

            gate_ok, gate_feedback, _ = self.verification_gate.evaluate()
            if not gate_ok and not is_grace:
                self._append_user_message(gate_feedback)
                continue

            final_text = transformed
            break

        if final_text and not final_text.startswith("["):
            self.memory_manager.sync_turn(
                user_message, final_text, session_id=self.session_id
            )

        if not self.session_title and final_text:
            self.session_title = generate_session_title(
                user_message, final_text, aux_client=None
            )

        bd = compute_context_breakdown(
            self.messages, self._active_schemas(), context_window=self.compressor.context_window
        )
        return finalize_turn(
            final_text=final_text,
            messages=self.messages,
            runtime_state=runtime_state,
            session_id=self.session_id,
            tainted=self.context_tainted,
            blocked=False,
            usage_accounting=self.usage,
            cache_tracker=self.cache_tracker,
            telemetry=self.telemetry,
            gauge=self.usage_gauge,
            budget=self.budget,
            context_ratio=bd.utilization_ratio,
            title=self.session_title,
        )
