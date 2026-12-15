"""Medical corpus chunker and multi-format ingestion (.jsonl, .json, .md, .txt)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_RED_FLAG_RE = re.compile(r"^(?:[-*]\s*)?(?:red\s*flag|红旗征|危急征象)[:：]\s*(.+)$", re.I)


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    source: str
    section: str
    specialty: str
    evidence_level: str
    text: str
    red_flags: tuple[str, ...] = ()


def tokenize_medical(text: str) -> list[str]:
    """Bilingual tokenizer producing English terms + CJK unigrams/bigrams."""
    tokens = [w.lower() for w in _WORD_RE.findall(text)]
    for seg in _CJK_RE.findall(text):
        chars = list(seg)
        tokens.extend(chars)
        tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 900
    overlap_chars: int = 120


def _split_with_overlap(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            # Prefer breaking on paragraph, sentence, or whitespace boundary
            window = cleaned[start:end]
            cut = max(
                window.rfind("\n\n"),
                window.rfind("。"),
                window.rfind(". "),
                window.rfind("\n"),
                window.rfind(" "),
            )
            if cut > max_chars // 3:
                end = start + cut + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        start = next_start
    return chunks


def _extract_red_flags(lines: list[str]) -> tuple[str, ...]:
    flags: list[str] = []
    for ln in lines:
        m = _RED_FLAG_RE.match(ln.strip())
        if m:
            raw = m.group(1)
            for item in re.split(r"[;；,，]", raw):
                tok = item.strip()
                if tok:
                    flags.append(tok)
    return tuple(dict.fromkeys(flags))


def chunk_markdown(
    text: str,
    *,
    source: str,
    specialty: str = "general",
    evidence_level: str = "Guideline",
    id_prefix: str = "DOC",
    config: ChunkingConfig | None = None,
) -> list[KnowledgeChunk]:
    """Split Markdown by headings (#/##/###) with clean sentence/paragraph overlap."""
    cfg = config or ChunkingConfig()
    sections: list[tuple[str, list[str]]] = []
    current_section = "Overview"
    buf: list[str] = []

    for line in text.splitlines():
        hm = _HEADING_RE.match(line)
        if hm:
            if buf:
                sections.append((current_section, buf))
                buf = []
            current_section = hm.group(2).strip()
        else:
            buf.append(line)
    if buf:
        sections.append((current_section, buf))

    src_hash = hashlib.sha1(source.encode("utf-8", errors="replace")).hexdigest()[:8].upper()
    out: list[KnowledgeChunk] = []
    seq = 1
    for sec_name, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        red_flags = _extract_red_flags(lines)
        for piece in _split_with_overlap(body, cfg.max_chars, cfg.overlap_chars):
            cid = f"{id_prefix}-{src_hash}-{seq:03d}"
            seq += 1
            out.append(
                KnowledgeChunk(
                    chunk_id=cid,
                    source=source,
                    section=sec_name,
                    specialty=specialty,
                    evidence_level=evidence_level,
                    text=piece,
                    red_flags=red_flags,
                )
            )
    return out


def _chunk_from_record(row: dict[str, Any], default_source: str, idx: int) -> KnowledgeChunk:
    text = str(
        row.get("text")
        or row.get("content")
        or row.get("indications_and_usage")
        or row.get("description")
        or ""
    ).strip()
    source = str(row.get("source") or row.get("title") or default_source)
    cid = str(row.get("chunk_id") or "").strip()
    if not cid:
        h = hashlib.sha1(f"{source}:{idx}:{text[:64]}".encode("utf-8")).hexdigest()[:8].upper()
        cid = f"REC-{h}-{idx:03d}"
    rf_raw = row.get("red_flags") or ()
    if isinstance(rf_raw, str):
        red_flags = tuple(x.strip() for x in re.split(r"[;；,，]", rf_raw) if x.strip())
    else:
        red_flags = tuple(str(x) for x in rf_raw)
    return KnowledgeChunk(
        chunk_id=cid,
        source=source,
        section=str(row.get("section") or row.get("topic") or "General"),
        specialty=str(row.get("specialty") or "general"),
        evidence_level=str(row.get("evidence_level") or "Guideline"),
        text=text,
        red_flags=red_flags,
    )


def ingest_path(
    path: str | Path,
    *,
    config: ChunkingConfig | None = None,
    specialty: str = "general",
    evidence_level: str = "Guideline",
) -> list[KnowledgeChunk]:
    """Recursively ingest .jsonl, .json (incl. openFDA), .md, and .txt files."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Corpus path not found: {p}")

    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    chunks: list[KnowledgeChunk] = []

    for fpath in files:
        suffix = fpath.suffix.lower()
        if suffix == ".jsonl":
            for idx, line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                ch = _chunk_from_record(row, fpath.name, idx)
                if ch.text:
                    chunks.append(ch)
        elif suffix == ".json":
            loaded = json.loads(fpath.read_text(encoding="utf-8"))
            rows = (
                loaded.get("results")
                if isinstance(loaded, dict) and isinstance(loaded.get("results"), list)
                else (loaded if isinstance(loaded, list) else [loaded])
            )
            for idx, row in enumerate(rows, start=1):
                if isinstance(row, dict):
                    ch = _chunk_from_record(row, fpath.name, idx)
                    if ch.text:
                        chunks.append(ch)
        elif suffix in (".md", ".markdown", ".txt"):
            text = fpath.read_text(encoding="utf-8", errors="replace")
            prefix = re.sub(r"[^A-Z0-9]+", "", fpath.stem.upper())[:8] or "DOC"
            chunks.extend(
                chunk_markdown(
                    text,
                    source=fpath.name,
                    specialty=specialty,
                    evidence_level=evidence_level,
                    id_prefix=prefix,
                    config=config,
                )
            )
    return chunks
