"""Thread-safe iteration budgets, monotonic deadlines, interrupt/steer, and ESTOP."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from pathlib import Path

from son.paths import get_son_home


def normalize_warning_ratio(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    return ratio if math.isfinite(ratio) and 0.0 < ratio < 1.0 else None


class IterationBudget:
    """Thread-safe iteration budget with refund and one-time final grace call."""

    def __init__(self, max_total: int, *, warning_ratio: float | None = 0.8) -> None:
        if max_total < 1:
            raise ValueError("max_total must be >= 1")
        self.max_total = max_total
        self.warning_ratio = normalize_warning_ratio(warning_ratio)
        self._used = 0
        self._grace_used = False
        self._lock = threading.Lock()

    def consume(self) -> bool:
        with self._lock:
            if self._used >= self.max_total:
                return False
            self._used += 1
            return True

    def refund(self) -> None:
        with self._lock:
            if self._used > 0:
                self._used -= 1

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_total - self._used)

    def should_warn(self) -> bool:
        if self.warning_ratio is None:
            return False
        with self._lock:
            return (self._used / self.max_total) >= self.warning_ratio

    def use_grace_call(self) -> bool:
        """Grant one final synthesis turn after normal budget exhaustion."""
        with self._lock:
            if self._grace_used:
                return False
            self._grace_used = True
            return True

    def reset(self) -> None:
        with self._lock:
            self._used = 0
            self._grace_used = False


class Deadline:
    """Monotonic wall-clock deadline for bounded turn and tool execution."""

    def __init__(self, timeout_seconds: float | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self._started = time.monotonic()
        self._deadline = (
            self._started + timeout_seconds if timeout_seconds is not None else None
        )

    def remaining_seconds(self) -> float | None:
        if self.timeout_seconds is None:
            return None
        return max(0.0, self.timeout_seconds - (time.monotonic() - self._started))

    @property
    def expired(self) -> bool:
        rem = self.remaining_seconds()
        return rem is not None and rem <= 0.0

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started)

    def clamp_timeout(self, requested: float) -> float:
        rem = self.remaining_seconds()
        if rem is None:
            return max(0.0, requested)
        return max(0.0, min(requested, rem))


class InterruptController:
    """Cooperative turn interrupt flag and mid-turn /steer message queue."""

    def __init__(self) -> None:
        self._interrupted = threading.Event()
        self._steer_lock = threading.Lock()
        self._steer_queue: deque[str] = deque()

    def request_interrupt(self) -> None:
        self._interrupted.set()

    def clear(self) -> None:
        self._interrupted.clear()

    @property
    def is_interrupted(self) -> bool:
        return self._interrupted.is_set()

    def push_steer(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            with self._steer_lock:
                self._steer_queue.append(cleaned)

    def drain_steers(self) -> list[str]:
        with self._steer_lock:
            items = list(self._steer_queue)
            self._steer_queue.clear()
            return items


class EmergencyStop:
    """In-memory and file-backed (<SON_HOME>/ESTOP) kill-switch."""

    def __init__(self, estop_file: Path | None = None) -> None:
        self._estop_file = estop_file
        self._active = False
        self._reason = ""
        self._lock = threading.Lock()

    def _path(self) -> Path:
        return self._estop_file if self._estop_file is not None else (get_son_home() / "ESTOP")

    def activate(self, reason: str = "Emergency stop activated", *, persist: bool = True) -> None:
        with self._lock:
            self._active = True
            self._reason = reason
            if persist:
                path = self._path()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(reason, encoding="utf-8")

    def clear(self) -> None:
        with self._lock:
            self._active = False
            self._reason = ""
            path = self._path()
            if path.exists():
                path.unlink(missing_ok=True)

    def is_active(self) -> bool:
        with self._lock:
            if self._active:
                return True
            return self._path().exists()

    def reason(self) -> str:
        with self._lock:
            if self._active and self._reason:
                return self._reason
            path = self._path()
            if path.exists():
                return path.read_text(encoding="utf-8", errors="replace").strip() or "ESTOP file present"
            return ""
