"""Modular dual-zone & pluggable memory package (SCP-079/Hermes-grade store + lifecycle)."""

from __future__ import annotations

from son.memory.clinical import (
    VALID_CLINICAL_CATEGORIES,
    ClinicalCategory,
    ClinicalFactsStore,
)
from son.memory.dual_zone import DualZoneMemory
from son.memory.lightrag_provider import LightRAGMemoryProvider
from son.memory.manager import MemoryManager, PrefetchOutcome, StuckCallGate
from son.memory.provider import (
    CORE_MEMORY_PROVIDER_SENTINELS,
    INDICATOR_GLYPH,
    PRE_COMPRESS_CHECKPOINT_API_VERSION,
    BuiltinDualZoneProvider,
    MemoryProvider,
    RecallStatus,
    ctx_bound,
    is_core_memory_provider,
    is_trivial_prompt,
    spawn_context_thread,
)
from son.memory.query_rewrite import build_memory_context_block, rewrite_recall_query
from son.memory.store import (
    ENTRY_DELIMITER,
    FAILURE_CLASS,
    MEMORY_BLOCK_HEADERS,
    SoftMemoryStore,
    SoftTarget,
    advisory_file_lock,
    atomic_write_text,
    detect_clinical_entities,
    find_matching_indices,
    normalize_for_match,
)

__all__ = [
    "BuiltinDualZoneProvider",
    "CORE_MEMORY_PROVIDER_SENTINELS",
    "ClinicalCategory",
    "ClinicalFactsStore",
    "DualZoneMemory",
    "ENTRY_DELIMITER",
    "FAILURE_CLASS",
    "INDICATOR_GLYPH",
    "LightRAGMemoryProvider",
    "MEMORY_BLOCK_HEADERS",
    "MemoryManager",
    "MemoryProvider",
    "PRE_COMPRESS_CHECKPOINT_API_VERSION",
    "PrefetchOutcome",
    "RecallStatus",
    "SoftMemoryStore",
    "SoftTarget",
    "StuckCallGate",
    "VALID_CLINICAL_CATEGORIES",
    "advisory_file_lock",
    "atomic_write_text",
    "build_memory_context_block",
    "ctx_bound",
    "detect_clinical_entities",
    "find_matching_indices",
    "is_core_memory_provider",
    "is_trivial_prompt",
    "normalize_for_match",
    "rewrite_recall_query",
    "spawn_context_thread",
]
