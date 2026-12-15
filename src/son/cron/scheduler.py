"""Cron job persistence and scheduler for medication & follow-up reminders."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from son.cron.schedule import matches_cron
from son.paths import cron_store_path


@dataclass
class CronJob:
    job_id: str
    name: str
    schedule: str
    prompt: str
    target_platform: str = ""
    target_chat_id: str = ""
    enabled: bool = True
    last_run_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CronJobStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else cron_store_path()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        loaded = json.loads(self.path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, list) else []

    def _save(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def list_jobs(self) -> list[CronJob]:
        return [CronJob(**row) for row in self._load()]

    def add_job(
        self,
        *,
        name: str,
        schedule: str,
        prompt: str,
        target_platform: str = "",
        target_chat_id: str = "",
        job_id: str | None = None,
    ) -> CronJob:
        # Validate cron expression eagerly
        matches_cron(schedule, datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc))
        rows = self._load()
        job = CronJob(
            job_id=job_id or uuid.uuid4().hex[:10],
            name=name,
            schedule=schedule,
            prompt=prompt,
            target_platform=target_platform,
            target_chat_id=target_chat_id,
            enabled=True,
        )
        rows.append(job.to_dict())
        self._save(rows)
        return job

    def remove_job(self, job_id: str) -> bool:
        rows = self._load()
        kept = [r for r in rows if r.get("job_id") != job_id]
        if len(kept) == len(rows):
            return False
        self._save(kept)
        return True

    def mark_ran(self, job_id: str, minute_stamp: str) -> None:
        rows = self._load()
        for r in rows:
            if r.get("job_id") == job_id:
                r["last_run_at"] = minute_stamp
                break
        self._save(rows)


class CronScheduler:
    """Evaluates due cron jobs and invokes delivery callbacks once per minute slot."""

    def __init__(self, store: CronJobStore | None = None) -> None:
        self.store = store or CronJobStore()

    @staticmethod
    def _minute_key(dt: datetime) -> str:
        return dt.strftime("%Y-%m-%dT%H:%M")

    def due_jobs(self, now: datetime) -> list[CronJob]:
        minute_key = self._minute_key(now)
        due: list[CronJob] = []
        for job in self.store.list_jobs():
            if not job.enabled:
                continue
            if job.last_run_at == minute_key:
                continue
            if matches_cron(job.schedule, now):
                due.append(job)
        return due

    def run_due(
        self,
        now: datetime,
        callback: Callable[[CronJob], Any],
    ) -> list[str]:
        minute_key = self._minute_key(now)
        executed: list[str] = []
        for job in self.due_jobs(now):
            callback(job)
            self.store.mark_ran(job.job_id, minute_key)
            executed.append(job.job_id)
        return executed
