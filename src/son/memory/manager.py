"""MemoryManager orchestrating built-in DualZoneMemory + at most one external MemoryProvider."""

from __future__ import annotations

import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from son.config import MemoryConfig, RuntimeMode
from son.memory.dual_zone import DualZoneMemory
from son.memory.lightrag_provider import LightRAGMemoryProvider
from son.memory.provider import (
    BuiltinDualZoneProvider,
    MemoryProvider,
    RecallStatus,
    ctx_bound,
    is_core_memory_provider,
    is_trivial_prompt,
)
from son.memory.query_rewrite import build_memory_context_block, rewrite_recall_query
from son.paths import get_son_home

_EGRESS_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9\-\._~\+\/]{20,}=*", re.I),
    re.compile(r"(?i)([?&](?:api_key|token|secret|signature|x-amz-signature)=)[^&\s]+"),
    re.compile(r"(?i)((?:api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?)([^\s'\",;]{8,})"),
)


def redact_for_egress(text: str) -> str:
    """Scrub API keys, bearer tokens, and URL query credentials before external memory egress."""
    if not text:
        return text
    out = text
    for pat in _EGRESS_SECRET_PATTERNS:
        if pat.groups >= 2:
            out = pat.sub(r"\1[REDACTED]", out)
        elif pat.groups == 1:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


class StuckCallGate:
    """Thread-safe admission circuit breaker protecting turns from wedged external memory backends."""

    def __init__(
        self,
        *,
        stall_seconds: float = 30.0,
        max_stuck: int = 4,
        probe_interval: float = 60.0,
        max_inflight: int = 16,
    ) -> None:
        self.stall_seconds = stall_seconds
        self.max_stuck = max_stuck
        self.probe_interval = probe_interval
        self.max_inflight = max_inflight
        self._lock = threading.Lock()
        self._inflight: dict[int, float] = {}
        self._next_token = 1
        self._last_success_ts = 0.0
        self._last_probe_ts = 0.0

    def try_acquire(self) -> int | None:
        now = time.monotonic()
        with self._lock:
            if len(self._inflight) >= self.max_inflight:
                return None
            overdue = sum(
                1
                for started in self._inflight.values()
                if started >= self._last_success_ts and (now - started) >= self.stall_seconds
            )
            if overdue >= self.max_stuck:
                if (now - self._last_probe_ts) < self.probe_interval:
                    return None
                self._last_probe_ts = now
            token = self._next_token
            self._next_token += 1
            self._inflight[token] = now
            return token

    def release(self, token: int, *, succeeded: bool) -> None:
        now = time.monotonic()
        with self._lock:
            self._inflight.pop(token, None)
            if succeeded:
                self._last_success_ts = now

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            overdue = sum(
                1
                for started in self._inflight.values()
                if started >= self._last_success_ts and (now - started) >= self.stall_seconds
            )
            return {
                "inflight": len(self._inflight),
                "overdue": overdue,
                "max_inflight": self.max_inflight,
                "max_stuck": self.max_stuck,
                "open": overdue >= self.max_stuck,
            }


@dataclass(frozen=True)
class PrefetchOutcome:
    context_block: str
    from_external: bool
    statuses: tuple[RecallStatus, ...] = ()


class MemoryManager:
    """Fans agent memory lifecycle hooks across built-in DualZoneMemory and <=1 external provider.

    Enforces:
    - ``data_synth`` hard isolation (zero external providers, zero prefetch/sync/checkpoints)
    - Single external provider cap (prevents schema bloat & backend conflicts)
    - Profile ownership binding (refuses cross-profile reuse on multiplexed processes)
    - Egress secret redaction before sending text to external providers
    - ContextVar-bound background threads + ``StuckCallGate`` circuit breaking
    """

    def __init__(
        self,
        *,
        mode: RuntimeMode,
        dual_zone: DualZoneMemory,
        config: MemoryConfig | None = None,
        external_provider: MemoryProvider | None = None,
        son_home: Path | None = None,
        gate: StuckCallGate | None = None,
    ) -> None:
        self.mode = mode
        self.dual_zone = dual_zone
        self.config = config or dual_zone.config
        self.builtin = BuiltinDualZoneProvider(dual_zone)
        self._external: MemoryProvider | None = None
        self._owner_home = (son_home or get_son_home()).resolve()
        self._gate = gate or StuckCallGate()
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="son-mem")
        self._sync_futures: list[Future[Any]] = []
        self._sync_lock = threading.Lock()
        self._last_recall: list[RecallStatus] = []
        self._initialized = False
        self._session_id = ""

        if external_provider is not None:
            self.register_external_provider(external_provider)

    @classmethod
    def from_config(
        cls,
        *,
        mode: RuntimeMode,
        dual_zone: DualZoneMemory,
        config: MemoryConfig | None = None,
        external_provider: MemoryProvider | None = None,
        son_home: Path | None = None,
    ) -> MemoryManager:
        cfg = config or dual_zone.config
        chosen_external = external_provider
        if chosen_external is None and mode == "companion" and not is_core_memory_provider(cfg.provider):
            prov_name = cfg.provider.strip().lower()
            if prov_name == "lightrag":
                api_key = os.environ.get(cfg.provider_api_key_env, "") if cfg.provider_api_key_env else ""
                chosen_external = LightRAGMemoryProvider(
                    base_url=cfg.provider_url,
                    api_key=api_key,
                    timeout=max(cfg.prefetch_timeout_seconds, 5.0),
                )
        return cls(
            mode=mode,
            dual_zone=dual_zone,
            config=cfg,
            external_provider=chosen_external,
            son_home=son_home,
        )

    @property
    def enabled(self) -> bool:
        return self.mode == "companion"

    @property
    def external_provider(self) -> MemoryProvider | None:
        return self._external

    def register_external_provider(self, provider: MemoryProvider) -> None:
        """Attach at most one external provider (forbidden in data_synth mode)."""
        if self.mode != "companion":
            raise RuntimeError("External memory providers are disabled in data_synth mode")
        if self._external is not None:
            raise ValueError(
                f"External memory provider {self._external.name!r} already registered; "
                f"refusing second provider {provider.name!r}"
            )
        self._external = provider

    def _assert_owner_home(self) -> None:
        current = get_son_home().resolve()
        if current != self._owner_home:
            raise RuntimeError(
                f"MemoryManager profile scope violation: initialized for {self._owner_home}, "
                f"called from {current}"
            )

    def initialize(self, session_id: str) -> None:
        self._assert_owner_home()
        self._session_id = session_id
        self.builtin.initialize(session_id, son_home=self._owner_home, mode=self.mode)
        if self.enabled and self._external is not None:
            self._external.initialize(session_id, son_home=self._owner_home, mode=self.mode)
        self._initialized = True

    def system_prompt_block(self) -> str:
        """Assemble session-start frozen memory block (always empty in data_synth mode)."""
        if not self.enabled:
            return ""
        parts: list[str] = []
        builtin_block = self.builtin.system_prompt_block().strip()
        if builtin_block:
            parts.append(builtin_block)
        if self._external is not None:
            try:
                ext_block = self._external.system_prompt_block().strip()
                if ext_block:
                    parts.append(ext_block)
            except Exception:
                pass
        return "\n\n".join(parts)

    def prefetch(
        self,
        user_message: str,
        *,
        recent_messages: list[dict[str, Any]] | None = None,
        session_id: str = "",
        timeout_seconds: float | None = None,
    ) -> PrefetchOutcome:
        """Per-turn dynamic recall across external provider (skips trivial prompts & data_synth)."""
        self._last_recall = []
        if not self.enabled or not self.config.prefetch_enabled or self._external is None:
            return PrefetchOutcome(context_block="", from_external=False)
        if is_trivial_prompt(user_message):
            return PrefetchOutcome(context_block="", from_external=False)

        self._assert_owner_home()
        rewritten = rewrite_recall_query(user_message, recent_messages)
        if not rewritten:
            return PrefetchOutcome(context_block="", from_external=False)
        safe_query = redact_for_egress(rewritten)

        token = self._gate.try_acquire()
        if token is None:
            return PrefetchOutcome(context_block="", from_external=False)

        eff_timeout = (
            timeout_seconds if timeout_seconds is not None else self.config.prefetch_timeout_seconds
        )
        sid = session_id or self._session_id
        provider = self._external

        def _run_prefetch() -> str:
            ok = False
            try:
                res = provider.prefetch(safe_query, session_id=sid)
                ok = True
                return res
            finally:
                self._gate.release(token, succeeded=ok)

        fut = self._executor.submit(ctx_bound(_run_prefetch))
        try:
            text = fut.result(timeout=eff_timeout)
        except (FutureTimeout, Exception):
            return PrefetchOutcome(context_block="", from_external=False)

        if not text or not text.strip():
            return PrefetchOutcome(context_block="", from_external=False)

        status = provider.last_recall_status() or RecallStatus(
            provider_label=provider.name, count=0
        )
        self._last_recall = [status]
        block = build_memory_context_block([(f"Memory:{provider.name}", text)])
        return PrefetchOutcome(
            context_block=block,
            from_external=bool(block),
            statuses=tuple(self._last_recall),
        )

    def describe_recall(self) -> list[str]:
        return [s.describe() for s in self._last_recall]

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        wait: bool = False,
    ) -> bool:
        """Asynchronously sync redacted turn exchange to external provider (companion mode only)."""
        if not self.enabled or not self.config.sync_enabled or self._external is None:
            return False
        self._assert_owner_home()
        token = self._gate.try_acquire()
        if token is None:
            return False

        safe_user = redact_for_egress(user_content)
        safe_asst = redact_for_egress(assistant_content)
        sid = session_id or self._session_id
        provider = self._external

        def _run_sync() -> None:
            ok = False
            try:
                provider.sync_turn(safe_user, safe_asst, session_id=sid)
                ok = True
            finally:
                self._gate.release(token, succeeded=ok)

        fut = self._executor.submit(ctx_bound(_run_sync))
        with self._sync_lock:
            self._sync_futures = [f for f in self._sync_futures if not f.done()]
            self._sync_futures.append(fut)
        if wait:
            fut.result(timeout=5.0)
        return True

    def on_pre_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "",
        require_checkpoint: bool | None = None,
    ) -> dict[str, Any]:
        """Run pre-compression checkpoint across active providers (v2 fail-closed capable)."""
        if not self.enabled or not self.config.pre_compress_checkpoint:
            return {"ok": True, "skipped": True, "providers": {}}

        self._assert_owner_home()
        strict = (
            self.config.strict_pre_compress
            if require_checkpoint is None
            else require_checkpoint
        )
        sid = session_id or self._session_id
        redacted_msgs = [
            {
                **m,
                "content": redact_for_egress(str(m.get("content") or ""))
                if isinstance(m.get("content"), str)
                else m.get("content"),
            }
            for m in messages
        ]

        report: dict[str, Any] = {}
        providers: list[MemoryProvider] = [self.builtin]
        if self._external is not None:
            providers.append(self._external)

        for prov in providers:
            try:
                report[prov.name] = prov.on_pre_compress(
                    redacted_msgs,
                    session_id=sid,
                    require_checkpoint=strict,
                )
            except Exception as exc:
                if strict:
                    raise RuntimeError(
                        f"Pre-compress memory checkpoint failed for provider {prov.name!r}: {exc}"
                    ) from exc
                report[prov.name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        all_ok = all(bool(r.get("ok", True)) for r in report.values())
        if strict and not all_ok:
            raise RuntimeError(f"Pre-compress memory checkpoint returned failure: {report}")
        return {"ok": all_ok, "providers": report}

    def health_report(self) -> dict[str, Any]:
        providers: dict[str, Any] = {"builtin": self.builtin.health()}
        if self._external is not None:
            providers[self._external.name] = self._external.health()
        return {
            "mode": self.mode,
            "enabled": self.enabled,
            "owner_home": str(self._owner_home),
            "gate": self._gate.snapshot(),
            "last_recall": self.describe_recall(),
            "providers": providers,
        }

    def shutdown(self, *, drain_timeout: float = 5.0) -> None:
        with self._sync_lock:
            pending = list(self._sync_futures)
            self._sync_futures.clear()
        deadline = time.monotonic() + drain_timeout
        for fut in pending:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                fut.result(timeout=remaining)
            except Exception:
                pass
        for prov in (self._external, self.builtin):
            if prov is not None:
                try:
                    prov.shutdown()
                except Exception:
                    pass
        self._executor.shutdown(wait=False, cancel_futures=True)
