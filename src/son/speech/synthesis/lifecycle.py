"""Ref-counted local TTS warm-up / keep-warm release lease manager."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _TimerSlot:
    timer: Any
    generation: int


@dataclass
class _ReleaseEntry:
    owner_key: str
    ctx: Context
    generation: int
    release_fn: Callable[[], Any] | None


class TTSLeaseManager:
    """Coordinate surface leases over resident local TTS engines with keep-warm teardown."""

    def __init__(
        self,
        *,
        default_keep_warm_seconds: float = 60.0,
        timer_factory: Callable[[float, Callable[[], None]], Any] = threading.Timer,
    ) -> None:
        self.default_keep_warm_seconds = float(default_keep_warm_seconds)
        self._timer_factory = timer_factory
        self._lease_lock = threading.Lock()
        self._teardown_lock = threading.RLock()
        self._leases: set[str] = set()
        self._owners: dict[str, tuple[Context, Callable[[], Any] | None]] = {}
        self._owner_generations: dict[str, int] = {}
        self._owner_keep_warm: dict[str, float] = {}
        self._pending_timer: _TimerSlot | None = None
        self._timer_generation = 0

    @property
    def active_leases(self) -> frozenset[str]:
        with self._lease_lock:
            return frozenset(self._leases)

    def acquire(
        self,
        lease_name: str,
        *,
        owner_key: str = "default",
        keep_warm_seconds: float | None = None,
        warm_fn: Callable[[], Any] | None = None,
        release_fn: Callable[[], Any] | None = None,
    ) -> bool:
        """Acquire *lease_name*; invokes *warm_fn* in the caller context when not already warm."""
        ctx = copy_context()
        with self._lease_lock:
            is_new = lease_name not in self._leases
            was_empty = not self._leases
            self._leases.add(lease_name)
            self._owner_generations[owner_key] = self._owner_generations.get(owner_key, 0) + 1
            existing_rel = self._owners.get(owner_key, (ctx, None))[1]
            self._owners[owner_key] = (ctx, release_fn if release_fn is not None else existing_rel)
            if keep_warm_seconds is not None:
                self._owner_keep_warm[owner_key] = max(0.0, float(keep_warm_seconds))
            cancelled_pending = self._cancel_timer_locked()

        should_warm = was_empty and not cancelled_pending
        if warm_fn is not None and should_warm:
            ctx.run(warm_fn)
        return is_new

    def release(
        self,
        lease_name: str,
        *,
        owner_key: str = "default",
        release_fn: Callable[[], Any] | None = None,
        keep_warm_seconds: float | None = None,
    ) -> bool:
        """Release *lease_name*; schedules keep-warm teardown when the last lease drops."""
        with self._lease_lock:
            if lease_name not in self._leases:
                return False
            self._leases.remove(lease_name)
            if release_fn is not None:
                ctx = self._owners.get(owner_key, (copy_context(), None))[0]
                self._owners[owner_key] = (ctx, release_fn)
            if self._leases:
                return True
            delay = (
                max(0.0, float(keep_warm_seconds))
                if keep_warm_seconds is not None
                else max(
                    [self._owner_keep_warm.get(k, self.default_keep_warm_seconds) for k in self._owners]
                    or [self.default_keep_warm_seconds]
                )
            )
            if delay <= 0.0:
                self._cancel_timer_locked()
            else:
                self._timer_generation += 1
                gen = self._timer_generation
                timer = self._timer_factory(delay, lambda g=gen: self._on_timer_fire(g))
                self._pending_timer = _TimerSlot(timer=timer, generation=gen)
                if hasattr(timer, "daemon"):
                    timer.daemon = True
                timer.start()
                return True

        # Immediate zero-delay teardown runs outside lease lock under teardown_lock.
        self._run_teardown(expected_timer_gen=None)
        return True

    def _cancel_timer_locked(self) -> bool:
        if self._pending_timer is None:
            return False
        slot = self._pending_timer
        self._pending_timer = None
        self._timer_generation += 1
        if hasattr(slot.timer, "cancel"):
            slot.timer.cancel()
        return True

    def _on_timer_fire(self, timer_gen: int) -> None:
        self._run_teardown(expected_timer_gen=timer_gen)

    def _run_teardown(self, *, expected_timer_gen: int | None) -> None:
        with self._teardown_lock:
            with self._lease_lock:
                if expected_timer_gen is not None:
                    if self._pending_timer is None or self._pending_timer.generation != expected_timer_gen:
                        return
                    self._pending_timer = None
                if self._leases:
                    return
                entries = [
                    _ReleaseEntry(
                        owner_key=k,
                        ctx=ctx,
                        generation=self._owner_generations.get(k, 0),
                        release_fn=rel,
                    )
                    for k, (ctx, rel) in self._owners.items()
                ]
                self._owners.clear()
                self._owner_keep_warm.clear()

            for entry in entries:
                if entry.release_fn is None:
                    continue
                with self._lease_lock:
                    if self._leases or self._owner_generations.get(entry.owner_key, 0) != entry.generation:
                        continue
                entry.ctx.run(entry.release_fn)


default_tts_lease_manager = TTSLeaseManager()
