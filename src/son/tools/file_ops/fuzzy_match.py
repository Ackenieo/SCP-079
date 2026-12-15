"""Three-tier fuzzy text matcher for surgical file patching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MatchStrategy = Literal["exact", "trailing_whitespace", "indent_shifted"]


@dataclass(frozen=True)
class MatchResult:
    start_idx: int
    end_idx: int
    matched_text: str
    strategy: MatchStrategy
    occurrence_count: int


def _line_spans(content: str) -> list[tuple[int, int, str]]:
    """Return [(start_offset, end_offset_incl_newline, line_text_without_nl), ...]."""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for raw_line in content.splitlines(keepends=True):
        stripped_nl = raw_line.rstrip("\r\n")
        spans.append((pos, pos + len(raw_line), stripped_nl))
        pos += len(raw_line)
    return spans


def _strip_common_indent(lines: list[str]) -> list[str]:
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return [ln.rstrip() for ln in lines]
    min_indent = min(len(ln) - len(ln.lstrip(" \t")) for ln in non_empty)
    return [ln[min_indent:].rstrip() if len(ln) >= min_indent else ln.rstrip() for ln in lines]


def find_best_match(content: str, target: str) -> MatchResult | None:
    """Find *target* in *content* using exact -> trailing-ws -> indent-shifted matching."""
    if not target:
        return None

    # Tier 1: Exact substring match
    first = content.find(target)
    if first != -1:
        count = content.count(target)
        return MatchResult(
            start_idx=first,
            end_idx=first + len(target),
            matched_text=target,
            strategy="exact",
            occurrence_count=count,
        )

    c_spans = _line_spans(content)
    t_lines = target.splitlines()
    if not c_spans or not t_lines or len(t_lines) > len(c_spans):
        return None

    # Tier 2: Trailing-whitespace-normalized line match
    t_rstrip = [ln.rstrip() for ln in t_lines]
    c_rstrip = [s[2].rstrip() for s in c_spans]
    matches_ws: list[tuple[int, int]] = []
    m_len = len(t_lines)
    for i in range(len(c_spans) - m_len + 1):
        if c_rstrip[i : i + m_len] == t_rstrip:
            start_off = c_spans[i][0]
            end_off = c_spans[i + m_len - 1][1]
            matches_ws.append((start_off, end_off))
    if matches_ws:
        s0, e0 = matches_ws[0]
        return MatchResult(
            start_idx=s0,
            end_idx=e0,
            matched_text=content[s0:e0],
            strategy="trailing_whitespace",
            occurrence_count=len(matches_ws),
        )

    # Tier 3: Indentation-shifted block match
    t_norm = _strip_common_indent(t_lines)
    matches_ind: list[tuple[int, int]] = []
    for i in range(len(c_spans) - m_len + 1):
        window_lines = [s[2] for s in c_spans[i : i + m_len]]
        if _strip_common_indent(window_lines) == t_norm:
            start_off = c_spans[i][0]
            end_off = c_spans[i + m_len - 1][1]
            matches_ind.append((start_off, end_off))
    if matches_ind:
        s0, e0 = matches_ind[0]
        return MatchResult(
            start_idx=s0,
            end_idx=e0,
            matched_text=content[s0:e0],
            strategy="indent_shifted",
            occurrence_count=len(matches_ind),
        )

    return None
