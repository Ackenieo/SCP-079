"""Modular clean-room AgentCore package and subsystem exports."""

from son.agent.auxiliary import (
    AuxAccounting,
    AuxiliaryClient,
    AuxiliaryHealth,
    AuxiliaryTask,
    generate_session_title,
)
from son.agent.budget import Deadline, EmergencyStop, InterruptController, IterationBudget
from son.agent.checkpoints import CheckpointManager, CheckpointRecord
from son.agent.context_engine import (
    ContextBreakdown,
    ContextCompressor,
    compute_context_breakdown,
    estimate_tokens,
    prune_old_tool_results,
    repair_transcript,
)
from son.agent.core import AgentCore, DEFAULT_COMPANION_PROMPT, DEFAULT_SYNTH_PROMPT
from son.agent.credentials import (
    CredentialEntry,
    CredentialPool,
    FallbackRoute,
    FallbackRouter,
    get_secret,
    scoped_secrets,
)
from son.agent.errors import ClassifiedError, FailoverReason, classify_error, compute_backoff
from son.agent.guardrails import (
    EmptyResponseGuard,
    GuardrailDecision,
    LoopCapConfig,
    RepetitionGuard,
    ToolLoopGuardrail,
)
from son.agent.prompt_builder import (
    PromptAssembler,
    SubdirectoryHintCollector,
    format_skill_command_message,
    load_workspace_context_files,
)
from son.agent.prompt_cache import PromptCacheTracker, diverged_at, request_pieces
from son.agent.redaction import (
    FileSafetyGuard,
    redact_mapping,
    redact_text,
    redact_trajectory_messages,
)
from son.agent.subagents import SubagentManager, SubagentResult, SubagentSpec
from son.agent.telemetry import MODEL_PRICING, TelemetryEmitter, UsageAccounting, UsageGauge
from son.agent.transport import (
    ChatCompletionsTransport,
    StreamCallbacks,
    parse_sse_stream,
    scrub_think_tags,
)
from son.agent.turn_phases import TurnResult
from son.agent.verify import (
    VerificationCheck,
    VerificationEvidence,
    VerificationReport,
    VerificationRunner,
    VerificationStopGate,
)
from son.agent.voice_route import VoiceTurnResult, VoiceTurnRouter

__all__ = [
    "AgentCore",
    "TurnResult",
    "DEFAULT_COMPANION_PROMPT",
    "DEFAULT_SYNTH_PROMPT",
    "IterationBudget",
    "Deadline",
    "InterruptController",
    "EmergencyStop",
    "FailoverReason",
    "ClassifiedError",
    "classify_error",
    "compute_backoff",
    "scoped_secrets",
    "get_secret",
    "CredentialEntry",
    "CredentialPool",
    "FallbackRoute",
    "FallbackRouter",
    "StreamCallbacks",
    "scrub_think_tags",
    "parse_sse_stream",
    "ChatCompletionsTransport",
    "load_workspace_context_files",
    "PromptAssembler",
    "SubdirectoryHintCollector",
    "format_skill_command_message",
    "request_pieces",
    "diverged_at",
    "PromptCacheTracker",
    "estimate_tokens",
    "ContextBreakdown",
    "compute_context_breakdown",
    "repair_transcript",
    "prune_old_tool_results",
    "ContextCompressor",
    "LoopCapConfig",
    "GuardrailDecision",
    "ToolLoopGuardrail",
    "RepetitionGuard",
    "EmptyResponseGuard",
    "redact_text",
    "redact_mapping",
    "redact_trajectory_messages",
    "FileSafetyGuard",
    "CheckpointRecord",
    "CheckpointManager",
    "VerificationCheck",
    "VerificationEvidence",
    "VerificationReport",
    "VerificationRunner",
    "VerificationStopGate",
    "AuxiliaryTask",
    "AuxiliaryHealth",
    "AuxAccounting",
    "AuxiliaryClient",
    "generate_session_title",
    "MODEL_PRICING",
    "UsageAccounting",
    "UsageGauge",
    "TelemetryEmitter",
    "SubagentSpec",
    "SubagentResult",
    "SubagentManager",
    "VoiceTurnResult",
    "VoiceTurnRouter",
]
