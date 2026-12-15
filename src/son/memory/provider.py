"""Pluggable MemoryProvider ABC, ContextVar thread binding, and trivial-prompt gating."""

from __future__ import annotations

import contextvars
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from son.config import RuntimeMode
from son.memory.dual_zone import DualZoneMemory

PRE_COMPRESS_CHECKPOINT_API_VERSION = 2
INDICATOR_GLYPH = "🧠"

CORE_MEMORY_PROVIDER_SENTINELS = frozenset({"", "default", "builtin", "built-in", "none"})

TRIVIAL_PROMPT_RE = re.compile(
    r"^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|"
    r"hi|hey|hello|yo|sup|continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k|"
    r"好的|好|行|嗯|嗯嗯|谢谢|感谢|继续|明白|收到|了解|可以|没问题|你好|嗨)"
    r"[\s!?.:;,\"'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`！？。，、；：]*$",
    re.IGNORECASE,
)


def is_core_memory_provider(name: str | None) -> bool:
    """True when ``memory.provider`` selects only the built-in store (no external plugin)."""
    return str(name or "").strip().lower() in CORE_MEMORY_PROVIDER_SENTINELS


def is_trivial_prompt(text: str | None) -> bool:
    """True for empty input, slash commands, and bare greetings/acks (skips unnecessary recall)."""
    stripped = (text or "").strip()
    if not stripped or stripped.startswith("/"):
        return True
    return bool(TRIVIAL_PROMPT_RE.match(stripped))


def ctx_bound(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Bind *fn* to the caller's ContextVars (preserves profile/ephemeral SON_HOME across threads)."""
    ctx = contextvars.copy_context()
    return lambda *args, **kwargs: ctx.run(fn, *args, **kwargs)


def spawn_context_thread(
    target: Callable[..., Any],
    *,
    name: str,
    daemon: bool = True,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> threading.Thread:
    """Create an unstarted thread executing *target* inside the spawner's ContextVars."""
    return threading.Thread(
        target=ctx_bound(target),
        args=args,
        kwargs=kwargs or {},
        name=name,
        daemon=daemon,
    )


@dataclass(frozen=True)
class RecallStatus:
    """Summary of the most recent memory prefetch for deterministic UI/telemetry indicators."""

    provider_label: str
    count: int
    glyph: str = INDICATOR_GLYPH

    def describe(self) -> str:
        if self.count > 0:
            return f"{self.glyph} {self.provider_label}: recalled {self.count} item(s)"
        return f"{self.glyph} {self.provider_label}: recalled context"


class MemoryProvider(ABC):
    """Abstract lifecycle contract for built-in and external memory providers.

    Lifecycle driven by ``MemoryManager``:
        initialize -> system_prompt_block (frozen once at session start)
                   -> prefetch / sync_turn (per turn)
                   -> on_pre_compress (before ContextCompressor drops turns)
                   -> shutdown (on session close)
    """

    pre_compress_api_version: int = PRE_COMPRESS_CHECKPOINT_API_VERSION
    is_external: bool = True

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    def initialize(
        self,
        session_id: str,
        *,
        son_home: Path,
        mode: RuntimeMode,
        **kwargs: Any,
    ) -> None:
        del session_id, son_home, mode, kwargs

    def system_prompt_block(self) -> str:
        """Static session-start block injected once into the frozen system prompt."""
        return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Per-turn dynamic recall injected ephemerally into the current turn's user request."""
        del query, session_id
        return ""

    def last_recall_status(self) -> RecallStatus | None:
        return None

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
    ) -> None:
        del user_content, assistant_content, session_id

    def on_pre_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "",
        require_checkpoint: bool = False,
    ) -> dict[str, Any]:
        """Checkpoint salient facts before conversation compaction drops old messages."""
        del messages, session_id, require_checkpoint
        return {"ok": True, "provider": self.name, "saved": 0}

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        del args, kwargs
        raise KeyError(f"MemoryProvider {self.name!r} does not handle tool {tool_name!r}")

    def health(self) -> dict[str, Any]:
        return {"provider": self.name, "ok": True}

    def shutdown(self) -> None:
        pass


class BuiltinDualZoneProvider(MemoryProvider):
    """Built-in provider wrapping DualZoneMemory (MEMORY.md / USER.md + CLINICAL_FACTS.json)."""

    is_external = False

    def __init__(self, dual_zone: DualZoneMemory) -> None:
        self.dual_zone = dual_zone
        self._session_id = ""

    @property
    def name(self) -> str:
        return "builtin"

    def initialize(
        self,
        session_id: str,
        *,
        son_home: Path,
        mode: RuntimeMode,
        **kwargs: Any,
    ) -> None:
        del son_home, mode, kwargs
        self._session_id = session_id

    def system_prompt_block(self) -> str:
        return self.dual_zone.frozen_snapshot()

    def on_pre_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "",
        require_checkpoint: bool = False,
    ) -> dict[str, Any]:
        del require_checkpoint
        if not self.dual_zone.enabled:
            return {"ok": True, "provider": self.name, "saved": 0, "skipped": "data_synth"}
        # Built-in store is explicitly curated; never auto-writes clinical_facts on compression.
        return {
            "ok": True,
            "provider": self.name,
            "saved": 0,
            "inspected_messages": len(messages),
            "session_id": session_id or self._session_id,
        }

    def health(self) -> dict[str, Any]:
        info = self.dual_zone.health()
        return {"provider": self.name, "ok": bool(info["clinical_ledger_ok"]), **info}
