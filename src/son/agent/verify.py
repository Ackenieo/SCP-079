"""Verification checks, evidence collection, and stop-gate enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class VerificationCheck:
    name: str
    check_fn: Callable[[], tuple[bool, str] | bool]
    required: bool = True


@dataclass(frozen=True)
class VerificationEvidence:
    name: str
    passed: bool
    required: bool
    detail: str = ""


@dataclass(frozen=True)
class VerificationReport:
    all_required_passed: bool
    evidences: tuple[VerificationEvidence, ...]


class VerificationRunner:
    """Runs registered checks and collects structured evidence."""

    def __init__(self, checks: list[VerificationCheck] | None = None) -> None:
        self.checks: list[VerificationCheck] = list(checks or [])

    def add_check(self, check: VerificationCheck) -> None:
        self.checks.append(check)

    def run(self) -> VerificationReport:
        evidences: list[VerificationEvidence] = []
        all_ok = True
        for chk in self.checks:
            try:
                raw = chk.check_fn()
                if isinstance(raw, tuple):
                    passed, detail = bool(raw[0]), str(raw[1])
                else:
                    passed, detail = bool(raw), ""
            except Exception as exc:
                passed, detail = False, f"{type(exc).__name__}: {exc}"
            if chk.required and not passed:
                all_ok = False
            evidences.append(
                VerificationEvidence(
                    name=chk.name,
                    passed=passed,
                    required=chk.required,
                    detail=detail,
                )
            )
        return VerificationReport(all_required_passed=all_ok, evidences=tuple(evidences))


class VerificationStopGate:
    """Prevents turn completion when required verification checks fail (bounded by max_retries)."""

    def __init__(self, runner: VerificationRunner, *, max_retries: int = 2) -> None:
        self.runner = runner
        self.max_retries = max_retries
        self.retries_used = 0

    def reset_for_turn(self) -> None:
        self.retries_used = 0

    def evaluate(self) -> tuple[bool, str, VerificationReport | None]:
        if not self.runner.checks:
            return True, "", None
        report = self.runner.run()
        if report.all_required_passed:
            return True, "", report
        if self.retries_used >= self.max_retries:
            return True, "", report
        self.retries_used += 1
        failed = [
            f"- {ev.name}: {ev.detail or 'failed'}"
            for ev in report.evidences
            if ev.required and not ev.passed
        ]
        feedback = "Required verification failed; resolve before finishing:\n" + "\n".join(failed)
        return False, feedback, report
