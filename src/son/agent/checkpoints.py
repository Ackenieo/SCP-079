"""Pre-edit file checkpoint snapshots and rollback manager."""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from son.paths import get_son_home


@dataclass(frozen=True)
class CheckpointRecord:
    checkpoint_id: str
    label: str
    created_at: str
    files: tuple[dict[str, Any], ...]


class CheckpointManager:
    """Snapshots target file contents under <SON_HOME>/checkpoints for safe rollback."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else (get_son_home() / "checkpoints")

    def create(
        self,
        paths: list[str | Path],
        *,
        label: str = "",
    ) -> CheckpointRecord:
        cid = uuid.uuid4().hex[:12]
        cp_dir = self.base_dir / cid
        blobs_dir = cp_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        created_at = datetime.now(timezone.utc).isoformat()

        file_entries: list[dict[str, Any]] = []
        for idx, raw in enumerate(paths):
            target = Path(raw).expanduser().resolve()
            if target.exists() and target.is_file():
                data = target.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                blob_name = f"{idx}_{sha[:12]}.bak"
                (blobs_dir / blob_name).write_bytes(data)
                file_entries.append(
                    {
                        "path": str(target),
                        "existed": True,
                        "blob": blob_name,
                        "sha256": sha,
                    }
                )
            else:
                file_entries.append(
                    {
                        "path": str(target),
                        "existed": False,
                        "blob": "",
                        "sha256": "",
                    }
                )

        manifest = {
            "checkpoint_id": cid,
            "label": label,
            "created_at": created_at,
            "files": file_entries,
        }
        (cp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return CheckpointRecord(
            checkpoint_id=cid,
            label=label,
            created_at=created_at,
            files=tuple(file_entries),
        )

    def list_checkpoints(self) -> list[CheckpointRecord]:
        if not self.base_dir.exists():
            return []
        records: list[CheckpointRecord] = []
        for cp_dir in self.base_dir.iterdir():
            manifest_path = cp_dir / "manifest.json"
            if not cp_dir.is_dir() or not manifest_path.exists():
                continue
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            records.append(
                CheckpointRecord(
                    checkpoint_id=data["checkpoint_id"],
                    label=data.get("label", ""),
                    created_at=data.get("created_at", ""),
                    files=tuple(data.get("files") or ()),
                )
            )
        records.sort(key=lambda r: r.created_at)
        return records

    def rollback(self, checkpoint_id: str) -> list[str]:
        cp_dir = self.base_dir / checkpoint_id
        manifest_path = cp_dir / "manifest.json"
        if not manifest_path.exists():
            raise KeyError(f"Checkpoint not found: {checkpoint_id}")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        restored: list[str] = []
        for entry in data.get("files") or []:
            target = Path(entry["path"])
            if entry.get("existed"):
                blob = cp_dir / "blobs" / entry["blob"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(blob.read_bytes())
                restored.append(str(target))
            else:
                if target.exists():
                    target.unlink()
                restored.append(str(target))
        return restored

    def prune(self, *, keep_last: int = 20) -> int:
        records = self.list_checkpoints()
        if len(records) <= keep_last:
            return 0
        to_remove = records[: len(records) - keep_last]
        for rec in to_remove:
            shutil.rmtree(self.base_dir / rec.checkpoint_id, ignore_errors=True)
        return len(to_remove)
