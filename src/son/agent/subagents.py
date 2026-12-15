"""Bounded parallel/sequential subagent spawning with depth limit and output redaction."""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from son.agent.redaction import redact_text
from son.config import RuntimeMode, SonConfig
from son.paths import ephemeral_case_home


@dataclass(frozen=True)
class SubagentSpec:
    role: str
    prompt: str
    toolsets: tuple[str, ...] | None = None
    max_iterations: int = 8
    output_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class SubagentResult:
    subagent_id: str
    role: str
    status: str  # completed | error | blocked
    output: str
    iterations_used: int
    tool_calls_count: int
    error: str = ""


def _validate_output_schema(output: str, schema: dict[str, Any]) -> str | None:
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError as exc:
        return f"Subagent output is not valid JSON for output_schema: {exc}"
    if not isinstance(parsed, dict):
        return "Subagent output_schema requires a JSON object"
    for req in schema.get("required") or ():
        if req not in parsed:
            return f"Subagent output missing required field: {req}"
    return None


class SubagentManager:
    """Manages child AgentCore executions with depth bounds, mode inheritance, and redaction."""

    def __init__(
        self,
        *,
        parent_config: SonConfig,
        agent_factory: Callable[..., Any],
        llm_client: Any = None,
        depth: int = 0,
        max_depth: int = 2,
    ) -> None:
        self.parent_config = parent_config
        self.agent_factory = agent_factory
        self.llm_client = llm_client
        self.depth = depth
        self.max_depth = max_depth
        self.ledger: list[SubagentResult] = []

    def spawn(self, spec: SubagentSpec) -> SubagentResult:
        sid = f"sub_{uuid.uuid4().hex[:8]}"
        if self.depth >= self.max_depth:
            res = SubagentResult(
                subagent_id=sid,
                role=spec.role,
                status="blocked",
                output="",
                iterations_used=0,
                tool_calls_count=0,
                error=f"Max subagent depth reached ({self.depth} >= {self.max_depth})",
            )
            self.ledger.append(res)
            return res

        mode: RuntimeMode = self.parent_config.runtime.mode
        child_cfg = self.parent_config.model_copy(
            update={
                "runtime": self.parent_config.runtime.model_copy(
                    update={"mode": mode, "max_iterations": spec.max_iterations}
                ),
                "tools": (
                    self.parent_config.tools.model_copy(update={"enabled_toolsets": spec.toolsets})
                    if spec.toolsets is not None
                    else self.parent_config.tools
                ),
            }
        )

        def _execute_child() -> SubagentResult:
            child = self.agent_factory(
                child_cfg,
                llm_client=self.llm_client,
                system_prompt=f"Subagent Role: {spec.role}. Complete the assigned task concisely.",
                depth=self.depth + 1,
            )
            try:
                turn = child.run_turn(spec.prompt)
                cleaned = redact_text(turn.final_response)
                if spec.output_schema is not None:
                    schema_err = _validate_output_schema(cleaned, spec.output_schema)
                    if schema_err:
                        return SubagentResult(
                            subagent_id=sid,
                            role=spec.role,
                            status="error",
                            output=cleaned,
                            iterations_used=turn.iterations,
                            tool_calls_count=turn.tool_calls_count,
                            error=schema_err,
                        )
                return SubagentResult(
                    subagent_id=sid,
                    role=spec.role,
                    status="completed",
                    output=cleaned,
                    iterations_used=turn.iterations,
                    tool_calls_count=turn.tool_calls_count,
                )
            except Exception as exc:
                return SubagentResult(
                    subagent_id=sid,
                    role=spec.role,
                    status="error",
                    output="",
                    iterations_used=0,
                    tool_calls_count=0,
                    error=f"{type(exc).__name__}: {exc}",
                )
            finally:
                child.close()

        if mode == "data_synth":
            with ephemeral_case_home("subagent", sid, cleanup=True):
                result = _execute_child()
        else:
            result = _execute_child()

        self.ledger.append(result)
        return result

    def run_batch(
        self,
        specs: list[SubagentSpec],
        *,
        max_workers: int = 4,
    ) -> list[SubagentResult]:
        if not specs:
            return []
        workers = min(max(1, max_workers), len(specs))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.spawn, sp) for sp in specs]
            return [fut.result() for fut in futures]
