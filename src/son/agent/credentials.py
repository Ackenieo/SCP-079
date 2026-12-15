"""Profile-scoped secrets, multi-key credential pool, and fallback routing."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator, Mapping

_SECRET_SCOPE_VAR: ContextVar[dict[str, str] | None] = ContextVar("son_secret_scope", default=None)


@contextmanager
def scoped_secrets(secrets: Mapping[str, str]) -> Iterator[None]:
    """Bind per-profile secrets in the current ContextVar without mutating os.environ."""
    current = _SECRET_SCOPE_VAR.get() or {}
    merged = {**current, **{k: str(v) for k, v in secrets.items()}}
    token = _SECRET_SCOPE_VAR.set(merged)
    try:
        yield
    finally:
        _SECRET_SCOPE_VAR.reset(token)


def get_secret(key: str, default: str = "") -> str:
    """Resolve secret from ContextVar scope first, falling back to os.environ."""
    scoped = _SECRET_SCOPE_VAR.get()
    if scoped is not None and key in scoped:
        return scoped[key]
    return os.environ.get(key, default)


@dataclass
class CredentialEntry:
    name: str
    api_key: str
    cooldown_until: float = 0.0
    model_cooldowns: dict[str, float] = field(default_factory=dict)
    failures: int = 0
    successes: int = 0


class CredentialPool:
    """Thread-safe API key rotation with per-key & per-model cooldown tracking."""

    def __init__(self, entries: list[CredentialEntry] | None = None) -> None:
        self._entries: list[CredentialEntry] = list(entries or [])
        self._lock = threading.Lock()
        self._cursor = 0

    def add(self, name: str, api_key: str) -> None:
        with self._lock:
            self._entries.append(CredentialEntry(name=name, api_key=api_key))

    def select(self, *, model: str | None = None, now: float | None = None) -> CredentialEntry | None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            if not self._entries:
                return None
            n = len(self._entries)
            for offset in range(n):
                idx = (self._cursor + offset) % n
                entry = self._entries[idx]
                if entry.cooldown_until > ts:
                    continue
                if model and entry.model_cooldowns.get(model, 0.0) > ts:
                    continue
                self._cursor = (idx + 1) % n
                return entry
            return None

    def report_success(self, name: str) -> None:
        with self._lock:
            for entry in self._entries:
                if entry.name == name:
                    entry.successes += 1
                    entry.failures = 0
                    entry.cooldown_until = 0.0
                    break

    def report_failure(
        self,
        name: str,
        reason: str = "",
        *,
        cooldown_seconds: float = 30.0,
        model: str | None = None,
        now: float | None = None,
    ) -> None:
        del reason
        ts = time.monotonic() if now is None else now
        until = ts + max(0.0, cooldown_seconds)
        with self._lock:
            for entry in self._entries:
                if entry.name == name:
                    entry.failures += 1
                    if model:
                        entry.model_cooldowns[model] = until
                    else:
                        entry.cooldown_until = until
                    break


@dataclass(frozen=True)
class FallbackRoute:
    name: str
    base_url: str
    model: str
    api_key: str = ""


class FallbackRouter:
    """Ordered route fallback chain with exponential cooldown per failed route."""

    def __init__(self, routes: list[FallbackRoute] | None = None) -> None:
        self._routes: list[FallbackRoute] = list(routes or [])
        self._cooldowns: dict[str, float] = {}
        self._fail_counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def routes(self) -> list[FallbackRoute]:
        with self._lock:
            return list(self._routes)

    def mark_failed(
        self,
        route_name: str,
        *,
        base_cooldown: float = 10.0,
        max_cooldown: float = 120.0,
        now: float | None = None,
    ) -> None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            fails = self._fail_counts.get(route_name, 0) + 1
            self._fail_counts[route_name] = fails
            delay = min(max_cooldown, base_cooldown * (2.0 ** (fails - 1)))
            self._cooldowns[route_name] = ts + delay

    def mark_succeeded(self, route_name: str) -> None:
        with self._lock:
            self._fail_counts[route_name] = 0
            self._cooldowns.pop(route_name, None)

    def next_available(
        self,
        *,
        exclude: set[str] | None = None,
        now: float | None = None,
    ) -> FallbackRoute | None:
        ts = time.monotonic() if now is None else now
        excluded = exclude or set()
        with self._lock:
            for route in self._routes:
                if route.name in excluded:
                    continue
                if self._cooldowns.get(route.name, 0.0) > ts:
                    continue
                return route
            return None
