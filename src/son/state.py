"""SQLite + FTS5 persistence store with hash-chained compliance audit ledger."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from son.paths import state_db_path

_ASCII_TERM_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CJK_STOP_BIGRAMS = frozenset(
    {
        "什么",
        "请问",
        "一下",
        "怎么",
        "可以",
        "告诉",
        "知道",
        "没有",
        "是否",
        "哪些",
        "还是",
        "或者",
        "另外",
        "我有",
        "这是",
        "那个",
    }
)
_CJK_STOP_CHARS = frozenset("的了我你是他在有和或吗呢吧啊嘛么什哪怎么以可会要能这那请对从于把被给让向到为着过得地吗")


def _extract_search_terms(query: str) -> list[str]:
    """Extract ASCII words and CJK bigrams/content chars for SQLite FTS5-miss fallback."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            terms.append(tok)

    for m in _ASCII_TERM_RE.finditer(query):
        _add(m.group(0).lower())
    for m in _CJK_RUN_RE.finditer(query):
        run = m.group(0)
        if len(run) <= 2:
            _add(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in _CJK_STOP_BIGRAMS:
                    _add(bg)
            for ch in run:
                if ch not in _CJK_STOP_CHARS:
                    _add(ch)
    return terms[:12]

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    profile TEXT NOT NULL DEFAULT 'default',
    model TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    reasoning TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    tool_call_id TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session_seq ON messages(session_id, seq);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    session_id UNINDEXED,
    role UNINDEXED,
    content,
    content='messages',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, session_id, role, content)
    VALUES (new.id, new.session_id, new.role, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, session_id, role, content)
    VALUES ('delete', old.id, old.session_id, old.role, old.content);
END;

CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_sha256 TEXT NOT NULL,
    entry_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compute_audit_hash(
    session_id: str,
    event_type: str,
    payload_json: str,
    prev_sha256: str,
    created_at: str,
) -> str:
    canonical = f"{prev_sha256}|{session_id}|{event_type}|{payload_json}|{created_at}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class StateStore:
    """Thread-local/explicitly-closed SQLite + FTS5 session & trajectory store."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else state_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Shared across the read-only tool thread pool; every access goes through self._lock.
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._lock = threading.RLock()
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize writers in-process (lock) and across processes (BEGIN IMMEDIATE)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.rollback()
                raise
            self._conn.commit()

    def create_session(
        self,
        *,
        session_id: str | None = None,
        mode: str = "companion",
        profile: str = "default",
        model: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        sid = session_id or uuid.uuid4().hex
        now = _utc_now()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions(session_id, mode, profile, model, metadata_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (sid, mode, profile, model, json.dumps(metadata or {}, ensure_ascii=False), now, now),
            )
        return sid

    def append_message(
        self,
        session_id: str,
        *,
        role: str,
        content: str = "",
        reasoning: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str = "",
        name: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = int(row["max_seq"]) + 1
            now = _utc_now()
            cur = conn.execute(
                """
                INSERT INTO messages(
                    session_id, seq, role, content, reasoning,
                    tool_calls_json, tool_call_id, name, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    next_seq,
                    role,
                    content,
                    reasoning,
                    json.dumps(tool_calls or [], ensure_ascii=False),
                    tool_call_id,
                    name,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
        return int(cur.lastrowid)

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item: dict[str, Any] = {
                "id": r["id"],
                "session_id": r["session_id"],
                "seq": r["seq"],
                "role": r["role"],
                "content": r["content"],
                "reasoning": r["reasoning"],
                "tool_calls": json.loads(r["tool_calls_json"]),
                "tool_call_id": r["tool_call_id"],
                "name": r["name"],
                "metadata": json.loads(r["metadata_json"]),
                "created_at": r["created_at"],
            }
            results.append(item)
        return results

    def list_sessions(self, *, mode: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if mode is not None:
                rows = self._conn.execute(
                    "SELECT * FROM sessions WHERE mode = ? ORDER BY updated_at DESC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "mode": r["mode"],
                "profile": r["profile"],
                "model": r["model"],
                "metadata": json.loads(r["metadata_json"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def search_messages(
        self,
        query: str,
        *,
        limit: int = 10,
        session_id: str | None = None,
        exclude_session_id: str | None = None,
        role: str | None = None,
    ) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned:
            return []

        filters: list[str] = []
        filter_params: list[Any] = []
        if session_id:
            filters.append("m.session_id = ?")
            filter_params.append(session_id)
        if exclude_session_id:
            filters.append("m.session_id != ?")
            filter_params.append(exclude_session_id)
        if role:
            filters.append("m.role = ?")
            filter_params.append(role)
        extra_sql = ("AND " + " AND ".join(filters)) if filters else ""

        tokens = [t for t in cleaned.replace('"', " ").split() if t]
        fts_rows: list[sqlite3.Row] = []
        if tokens:
            fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
            with self._lock:
                fts_rows = self._conn.execute(
                    f"""
                    SELECT m.session_id, m.seq, m.role, m.content, m.created_at
                    FROM messages_fts f
                    JOIN messages m ON m.id = f.rowid
                    WHERE messages_fts MATCH ? {extra_sql}
                    ORDER BY bm25(messages_fts)
                    LIMIT ?
                    """,
                    (fts_query, *filter_params, limit),
                ).fetchall()
        if fts_rows:
            return [dict(r) for r in fts_rows]

        # SQLite unicode61 does not segment CJK or unspaced CJK+ASCII (e.g. "我叫richard"), so fall back to LIKE.
        terms = _extract_search_terms(cleaned)
        if not terms:
            return []
        like_clauses: list[str] = []
        like_params: list[Any] = []
        for term in terms:
            escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like_clauses.append("LOWER(m.content) LIKE ? ESCAPE '\\'")
            like_params.append(f"%{escaped}%")
        where_parts = [f"({' OR '.join(like_clauses)})", *filters]
        with self._lock:
            candidates = self._conn.execute(
                f"""
                SELECT m.id, m.session_id, m.seq, m.role, m.content, m.created_at
                FROM messages m
                WHERE {' AND '.join(where_parts)}
                ORDER BY m.id DESC
                LIMIT 200
                """,
                (*like_params, *filter_params),
            ).fetchall()

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for r in candidates:
            low = str(r["content"]).lower()
            score = sum((len(t) * len(t)) for t in terms if t in low)
            if score > 0:
                scored.append(
                    (
                        score,
                        int(r["id"]),
                        {
                            "session_id": r["session_id"],
                            "seq": r["seq"],
                            "role": r["role"],
                            "content": r["content"],
                            "created_at": r["created_at"],
                        },
                    )
                )
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def append_audit(
        self,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> str:
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self._write_tx() as conn:
            last = conn.execute(
                "SELECT entry_sha256 FROM audit_events ORDER BY id DESC LIMIT 1"
            ).fetchone()
            prev_sha = str(last["entry_sha256"]) if last else ("0" * 64)
            created_at = _utc_now()
            entry_sha = _compute_audit_hash(
                session_id, event_type, payload_json, prev_sha, created_at
            )
            conn.execute(
                """
                INSERT INTO audit_events(session_id, event_type, payload_json, prev_sha256, entry_sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, event_type, payload_json, prev_sha, entry_sha, created_at),
            )
        return entry_sha

    def verify_audit_chain(self) -> bool:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, event_type, payload_json, prev_sha256, entry_sha256, created_at "
                "FROM audit_events ORDER BY id ASC"
            ).fetchall()
        expected_prev = "0" * 64
        for r in rows:
            if r["prev_sha256"] != expected_prev:
                return False
            actual = _compute_audit_hash(
                r["session_id"],
                r["event_type"],
                r["payload_json"],
                r["prev_sha256"],
                r["created_at"],
            )
            if actual != r["entry_sha256"]:
                return False
            expected_prev = actual
        return True

    def export_session_dict(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            sess = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if sess is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        return {
            "session_id": sess["session_id"],
            "mode": sess["mode"],
            "profile": sess["profile"],
            "model": sess["model"],
            "metadata": json.loads(sess["metadata_json"]),
            "created_at": sess["created_at"],
            "updated_at": sess["updated_at"],
            "messages": self.get_messages(session_id),
        }
