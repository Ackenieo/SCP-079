"""Multi-phase turn engine: preflight, request assembly, failover, response check, tool round, finalize."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from son.agent.budget import Deadline, EmergencyStop, InterruptController, IterationBudget
from son.agent.context_engine import ContextCompressor, repair_transcript
from son.agent.credentials import CredentialPool, FallbackRouter
from son.agent.errors import classify_error, compute_backoff
from son.agent.guardrails import EmptyResponseGuard, RepetitionGuard, ToolLoopGuardrail
from son.agent.prompt_builder import SubdirectoryHintCollector
from son.agent.prompt_cache import PromptCacheTracker
from son.agent.redaction import redact_mapping, redact_text
from son.agent.telemetry import TelemetryEmitter, UsageAccounting, UsageGauge
from son.agent.transport import ChatCompletionsTransport, StreamCallbacks, scrub_think_tags
from son.agent.verify import VerificationStopGate
from son.hooks import HookBus
from son.llm import LLMResponse
from son.state import StateStore
from son.tools.registry import ToolDispatchResult, ToolRegistry

READ_ONLY_BATCH_TOOLS = frozenset(
    {
        "read_file",
        "search_files",
        "skill_view",
        "session_search",
        "clinical_rag_search",
        "web_search",
    }
)


@dataclass(frozen=True)
class TurnResult:
    final_response: str
    messages: tuple[dict[str, Any], ...]
    tool_calls_count: int
    iterations: int
    session_id: str
    tainted: bool = False
    blocked: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    compacted: bool = False
    cache_divergences: int = 0
    guardrail_halted: bool = False
    reasoning: str = ""
    title: str = ""


@dataclass
class TurnRuntimeState:
    iterations: int = 0
    tool_calls_count: int = 0
    compacted: bool = False
    guardrail_halted: bool = False
    reasoning_acc: list[str] = field(default_factory=list)
    active_credential_name: str | None = None
    active_route_name: str | None = None
    active_base_url: str | None = None
    active_api_key: str | None = None
    active_model: str | None = None
    stream_enabled: bool = False


def run_preflight(
    messages: list[dict[str, Any]],
    *,
    estop: EmergencyStop,
    deadline: Deadline,
    budget: IterationBudget,
    compressor: ContextCompressor,
    tools: list[dict[str, Any]] | None,
    threshold_messages: int,
    session_id: str,
    aux_client: Any,
    telemetry: TelemetryEmitter,
    on_pre_compress: Any = None,
) -> tuple[list[dict[str, Any]], str | None, bool, bool]:
    """Return (messages, halt_reason, compacted, is_grace_call)."""
    if estop.is_active():
        return messages, f"Emergency stop active: {estop.reason()}", False, False
    if deadline.expired:
        return messages, "Turn deadline expired before model call.", False, False

    is_grace = False
    if not budget.consume():
        if budget.use_grace_call():
            is_grace = True
        else:
            return messages, "[Reached max_iterations without final text response]", False, False

    working = repair_transcript(messages)
    compacted = False
    if compressor.should_compact(working, tools, threshold_messages=threshold_messages):
        working, compacted = compressor.compress(
            working,
            session_id=session_id,
            aux_client=aux_client,
            on_pre_compress=on_pre_compress,
        )
        if compacted:
            telemetry.emit("compaction", session_id=session_id, count=compressor.compaction_count)

    return working, None, compacted, is_grace


def assemble_request(
    messages: list[dict[str, Any]],
    *,
    model: str,
    tools: list[dict[str, Any]] | None,
    hook_bus: HookBus,
    hook_ctx: dict[str, Any],
    cache_tracker: PromptCacheTracker,
    telemetry: TelemetryEmitter,
    session_id: str,
    is_grace_call: bool = False,
    recalled_memory: str | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Run pre_llm_call hook, observe prompt-cache prefix stability, and prepare request copy."""
    pre = hook_bus.run_pre_llm_call(messages, hook_ctx)
    if pre.action == "block":
        return None, pre.message or "LLM request blocked by security hook."

    req_msgs = [dict(m) for m in messages]
    if recalled_memory:
        for idx in range(len(req_msgs) - 1, -1, -1):
            if req_msgs[idx].get("role") == "user":
                req_msgs[idx]["content"] = (
                    f"{req_msgs[idx].get('content', '')}\n\n{recalled_memory}"
                )
                break

    if pre.action == "modify" and pre.payload:
        for idx in range(len(req_msgs) - 1, -1, -1):
            if req_msgs[idx].get("role") == "user":
                req_msgs[idx]["content"] = (
                    f"{req_msgs[idx].get('content', '')}\n\n[Hook Context]\n{pre.payload}"
                )
                break

    if is_grace_call:
        req_msgs.append(
            {
                "role": "user",
                "content": "[Budget Notice] Iteration budget reached. Synthesize your final answer now without calling tools.",
            }
        )

    divergence = cache_tracker.observe_request(
        model=model,
        tools=None if is_grace_call else tools,
        messages=req_msgs,
    )
    if divergence not in ("none", "unknown"):
        telemetry.emit("cache_divergence", session_id=session_id, diverged_at=divergence)
    return req_msgs, None


def call_llm_with_failover(
    req_msgs: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    transport: ChatCompletionsTransport,
    runtime_state: TurnRuntimeState,
    compressor: ContextCompressor,
    credential_pool: CredentialPool | None,
    fallback_router: FallbackRouter | None,
    session_id: str,
    aux_client: Any,
    callbacks: StreamCallbacks | None,
    deadline: Deadline,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_recovery_attempts: int = 4,
    on_pre_compress: Any = None,
) -> tuple[LLMResponse, list[dict[str, Any]], bool]:
    """Invoke LLM transport with classified-error recovery (compress, rotate key, fallback, non-stream)."""
    working_msgs = req_msgs
    compacted_during_call = False
    tried_routes: set[str] = set()
    if runtime_state.active_route_name:
        tried_routes.add(runtime_state.active_route_name)

    # Select initial pooled credential if caller didn't force one
    if credential_pool is not None and runtime_state.active_api_key is None:
        entry = credential_pool.select(model=runtime_state.active_model or transport.config.model)
        if entry is not None:
            runtime_state.active_credential_name = entry.name
            runtime_state.active_api_key = entry.api_key

    last_exc: Exception | None = None
    for attempt in range(max_recovery_attempts):
        eff_timeout = deadline.clamp_timeout(transport.config.timeout_seconds)
        if deadline.timeout_seconds is not None and eff_timeout <= 0:
            raise TimeoutError("Turn deadline expired during LLM failover")

        try:
            resp = transport.send(
                working_msgs,
                tools=tools,
                base_url=runtime_state.active_base_url,
                api_key=runtime_state.active_api_key,
                model=runtime_state.active_model,
                stream=runtime_state.stream_enabled,
                callbacks=callbacks,
                timeout_seconds=eff_timeout if deadline.timeout_seconds is not None else None,
            )
            if credential_pool is not None and runtime_state.active_credential_name:
                credential_pool.report_success(runtime_state.active_credential_name)
            if fallback_router is not None and runtime_state.active_route_name:
                fallback_router.mark_succeeded(runtime_state.active_route_name)
            return resp, working_msgs, compacted_during_call
        except Exception as exc:
            last_exc = exc
            classified = classify_error(exc)
            if not classified.retryable or attempt + 1 >= max_recovery_attempts:
                raise

            if classified.should_disable_streaming and runtime_state.stream_enabled:
                runtime_state.stream_enabled = False
                continue

            if classified.should_compress:
                compressed, did_compact = compressor.compress(
                    working_msgs,
                    session_id=session_id,
                    aux_client=aux_client,
                    keep_recent=4,
                    on_pre_compress=on_pre_compress,
                )
                if did_compact:
                    working_msgs = compressed
                    compacted_during_call = True
                    continue

            if classified.should_merge_roles:
                working_msgs = repair_transcript(working_msgs)
                continue

            if classified.should_rotate_credential and credential_pool is not None:
                if runtime_state.active_credential_name:
                    credential_pool.report_failure(
                        runtime_state.active_credential_name,
                        classified.reason.value,
                        cooldown_seconds=classified.retry_after_seconds or 30.0,
                        model=runtime_state.active_model or transport.config.model,
                    )
                nxt = credential_pool.select(model=runtime_state.active_model or transport.config.model)
                if nxt is not None:
                    runtime_state.active_credential_name = nxt.name
                    runtime_state.active_api_key = nxt.api_key
                    continue

            if classified.should_fallback and fallback_router is not None:
                if runtime_state.active_route_name:
                    fallback_router.mark_failed(runtime_state.active_route_name)
                route = fallback_router.next_available(exclude=tried_routes)
                if route is not None:
                    tried_routes.add(route.name)
                    runtime_state.active_route_name = route.name
                    runtime_state.active_base_url = route.base_url
                    runtime_state.active_model = route.model
                    if route.api_key:
                        runtime_state.active_api_key = route.api_key
                    continue

            sleep_fn(compute_backoff(attempt, retry_after=classified.retry_after_seconds))

    assert last_exc is not None
    raise last_exc


def process_response(
    response: LLMResponse,
    *,
    empty_guard: EmptyResponseGuard,
    repetition_guard: RepetitionGuard,
) -> tuple[str, str, str]:
    """Scrub <think> tags and evaluate empty/repetition/truncation signals.

    Returns ``(clean_content, combined_reasoning, control_signal)`` where
    ``control_signal`` is one of ``"ok"``, ``"nudge_empty"``, ``"abort_empty"``,
    ``"truncated"``, or ``"repetitive"``.
    """
    clean_content, tag_reasoning = scrub_think_tags(response.content or "")
    combined_reasoning = "\n\n".join(p for p in (response.reasoning, tag_reasoning) if p)

    if response.tool_calls:
        empty_guard.reset()
        return clean_content, combined_reasoning, "ok"

    if not clean_content.strip():
        verdict = empty_guard.record_empty()
        return "", combined_reasoning, ("abort_empty" if verdict == "abort" else "nudge_empty")

    empty_guard.reset()
    if repetition_guard.is_repetitive(clean_content):
        return clean_content, combined_reasoning, "repetitive"
    if response.finish_reason == "length":
        return clean_content, combined_reasoning, "truncated"
    return clean_content, combined_reasoning, "ok"


def execute_tool_round(
    response: LLMResponse,
    *,
    messages: list[dict[str, Any]],
    registry: ToolRegistry,
    hook_bus: HookBus,
    guardrail: ToolLoopGuardrail,
    estop: EmergencyStop,
    hint_collector: SubdirectoryHintCollector,
    state: StateStore,
    session_id: str,
    tool_ctx_fn: Callable[[], dict[str, Any]],
    telemetry: TelemetryEmitter,
    runtime_state: TurnRuntimeState,
    on_tainted: Callable[[], None],
) -> bool:
    """Execute one batch of tool calls; returns True if guardrail halted the turn."""
    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": response.content or "",
        "tool_calls": [tc.to_openai_dict() for tc in response.tool_calls],
    }
    if response.reasoning:
        assistant_msg["reasoning"] = response.reasoning
    messages.append(assistant_msg)
    state.append_message(
        session_id,
        role="assistant",
        content=response.content or "",
        reasoning=response.reasoning,
        tool_calls=[tc.to_openai_dict() for tc in response.tool_calls],
    )

    if estop.is_active():
        for tc in response.tool_calls:
            out = json.dumps({"success": False, "blocked": True, "error": f"ESTOP: {estop.reason()}"})
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": out})
            state.append_message(session_id, role="tool", content=out, tool_call_id=tc.id, name=tc.name)
        runtime_state.guardrail_halted = True
        return True

    parsed_items: list[tuple[Any, dict[str, Any] | None, str | None]] = []
    for tc in response.tool_calls:
        runtime_state.tool_calls_count += 1
        try:
            parsed = tc.parsed_arguments()
            parsed_items.append((tc, parsed, None))
        except ValueError as exc:
            parsed_items.append((tc, None, str(exc)))

    # Pre-call guardrail check
    pre_decisions = []
    for tc, parsed, parse_err in parsed_items:
        if parse_err is not None or parsed is None:
            pre_decisions.append(None)
            continue
        dec = guardrail.before_call(tc.name, parsed)
        pre_decisions.append(dec)

    can_parallel = (
        len(parsed_items) > 1
        and all(
            err is None and parsed is not None and tc.name in READ_ONLY_BATCH_TOOLS
            and (dec is None or dec.action != "halt")
            for (tc, parsed, err), dec in zip(parsed_items, pre_decisions)
        )
    )

    dispatch_results: list[ToolDispatchResult | None] = [None] * len(parsed_items)
    base_ctx = tool_ctx_fn()

    if can_parallel:
        with ThreadPoolExecutor(max_workers=min(4, len(parsed_items))) as pool:
            futs = [
                (
                    idx,
                    pool.submit(
                        registry.dispatch,
                        tc.name,
                        parsed,  # type: ignore[arg-type]
                        context=dict(base_ctx),
                        hook_bus=hook_bus,
                    ),
                )
                for idx, (tc, parsed, _) in enumerate(parsed_items)
            ]
            for idx, fut in futs:
                dispatch_results[idx] = fut.result()
    else:
        for idx, ((tc, parsed, err), dec) in enumerate(zip(parsed_items, pre_decisions)):
            if err is not None or parsed is None:
                dispatch_results[idx] = ToolDispatchResult(
                    output=json.dumps({"success": False, "error": err}),
                    tainted=False,
                    blocked=False,
                )
                continue
            if dec is not None and dec.action == "halt":
                runtime_state.guardrail_halted = True
                dispatch_results[idx] = ToolDispatchResult(
                    output=json.dumps({"success": False, "blocked": True, "error": dec.message}),
                    tainted=False,
                    blocked=True,
                )
                continue
            dispatch_results[idx] = registry.dispatch(
                tc.name,
                parsed,
                context=tool_ctx_fn(),
                hook_bus=hook_bus,
            )

    halted = runtime_state.guardrail_halted
    ws_dir = base_ctx.get("workspace_dir")

    for (tc, parsed, _), pre_dec, res in zip(parsed_items, pre_decisions, dispatch_results):
        assert res is not None
        out_str = res.output
        if res.tainted:
            on_tainted()

        is_err = '"success": false' in out_str.lower()
        post_dec = guardrail.record_outcome(tc.name, parsed or {}, out_str, is_error=is_err)
        if post_dec.stub_result is not None:
            out_str = post_dec.stub_result

        if pre_dec is not None and pre_dec.action == "warn":
            out_str = f"{out_str}\n\n[Guardrail Warning] {pre_dec.message}"
        if post_dec.action == "steer":
            out_str = f"{out_str}\n\n[Guardrail Steer] {post_dec.message}"
        elif post_dec.action == "halt":
            halted = True
            runtime_state.guardrail_halted = True
            out_str = f"{out_str}\n\n[Guardrail Halt] {post_dec.message}"
            telemetry.emit("guardrail_halt", session_id=session_id, tool=tc.name)

        if tc.name in ("read_file", "write_file") and parsed and parsed.get("path"):
            hint = hint_collector.collect_for_path(str(parsed["path"]), ws_dir)
            if hint:
                out_str = f"{out_str}\n\n{hint}"

        state.append_audit(
            session_id,
            "tool_call",
            redact_mapping(
                {"tool": tc.name, "blocked": res.blocked, "tainted": res.tainted, "halted": halted}
            ),
        )
        messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": out_str})
        state.append_message(
            session_id,
            role="tool",
            content=redact_text(out_str),
            tool_call_id=tc.id,
            name=tc.name,
            metadata={"tainted": res.tainted, "blocked": res.blocked},
        )

    return halted


def finalize_turn(
    *,
    final_text: str,
    messages: list[dict[str, Any]],
    runtime_state: TurnRuntimeState,
    session_id: str,
    tainted: bool,
    blocked: bool,
    usage_accounting: UsageAccounting,
    cache_tracker: PromptCacheTracker,
    telemetry: TelemetryEmitter,
    gauge: UsageGauge,
    budget: IterationBudget,
    context_ratio: float,
    title: str = "",
) -> TurnResult:
    alerts = gauge.evaluate(
        context_ratio=context_ratio,
        budget_used=budget.used,
        budget_max=budget.max_total,
        cost_usd=usage_accounting.estimated_cost_usd,
    )
    telemetry.emit(
        "turn_summary",
        session_id=session_id,
        iterations=runtime_state.iterations,
        tool_calls=runtime_state.tool_calls_count,
        compacted=runtime_state.compacted,
        cache_divergences=cache_tracker.divergence_count,
        alerts=alerts,
    )
    return TurnResult(
        final_response=final_text,
        messages=tuple(messages),
        tool_calls_count=runtime_state.tool_calls_count,
        iterations=runtime_state.iterations,
        session_id=session_id,
        tainted=tainted,
        blocked=blocked,
        usage=usage_accounting.to_dict(),
        compacted=runtime_state.compacted,
        cache_divergences=cache_tracker.divergence_count,
        guardrail_halted=runtime_state.guardrail_halted,
        reasoning="\n\n".join(r for r in runtime_state.reasoning_acc if r),
        title=title,
    )
