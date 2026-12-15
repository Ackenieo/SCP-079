"""Deterministic cleanup converting Markdown/clinical output into natural spoken prose."""

from __future__ import annotations

import html
import re

_HEADING_SENTINEL = "\x00"

_MD_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^()]|\([^)]*\))*\)")
_URL_RE = re.compile(r"https?://\S+")
_MEDIA_PATH_RE = re.compile(r"MEDIA:\S+?(?=[.,;:!?)\]]*(?:\s|$))")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", flags=re.DOTALL)
_MD_UNDERSCORE_BOLD_RE = re.compile(r"__(.+?)__", flags=re.DOTALL)
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", flags=re.DOTALL)
_MD_UNDERSCORE_ITALIC_RE = re.compile(r"(?<!_)_(?!_)(.+?)(?<!_)_(?!_)", flags=re.DOTALL)
_MD_STRIKE_RE = re.compile(r"~~(.+?)~~", flags=re.DOTALL)
_MD_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", flags=re.MULTILINE)
_MD_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", flags=re.MULTILINE)
_MD_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", flags=re.MULTILINE)
_MD_HR_RE = re.compile(r"^\s*[-*_]{3,}\s*$", flags=re.MULTILINE)
_MD_TABLE_PIPE_RE = re.compile(r"\s*\|\s*")

_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    flags=re.IGNORECASE,
)
_CHUNK_CITATION_RE = re.compile(
    r"\[\s*(?:chunk_id\s*[:=]\s*)?[A-Z][A-Z0-9_-]{3,}-\d{2,}\s*\]"
    r"|\bchunk_id\s*[:=]\s*[A-Za-z0-9_.:-]+\b",
    flags=re.IGNORECASE,
)
_HEX_HASH_RE = re.compile(r"\b[0-9a-f]{16,}\b", flags=re.IGNORECASE)
_DENSE_IDENT_RE = re.compile(
    r"\b(?:[a-z0-9]+_[a-z0-9]+_[a-z0-9_]+|[A-Z]{2,}[0-9]*-[A-Z0-9-]{2,})\b"
)

_EMOJI_RE = re.compile(
    "[\U0001F1E6-\U0001F1FF\U0001F300-\U0001F5FF\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF\U0001F700-\U0001F77F\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF]+",
    flags=re.UNICODE,
)
_VARIATION_SELECTOR_RE = re.compile("[\uFE0E\uFE0F]")

_DEGREE_UNITS: tuple[tuple[str, str], ...] = (("C", "Celsius"), ("F", "Fahrenheit"))
_UNIT_WORDS: tuple[tuple[str, str], ...] = (
    (r"mmHg", "millimetres of mercury"),
    (r"mg\s*/\s*dL", "milligrams per decilitre"),
    (r"mmol\s*/\s*L", "millimoles per litre"),
    (r"km\s*/\s*h", "kilometres per hour"),
    (r"bpm", "beats per minute"),
    (r"mL", "millilitres"),
    (r"mg", "milligrams"),
    (r"cm", "centimetres"),
    (r"mm", "millimetres"),
)
_CURRENCY_WORDS: tuple[tuple[str, str, int], ...] = (
    (r"US\$", "US dollars ", re.IGNORECASE),
    (r"NZ\$", "New Zealand dollars ", re.IGNORECASE),
    (r"A\$", "Australian dollars ", re.IGNORECASE),
    ("€", "euros ", 0),
    ("£", "pounds ", 0),
    ("¥", "yuan ", 0),
    (r"\$", "dollars ", 0),
)


def strip_markdown_for_tts(text: str) -> str:
    """Strip Markdown/IM markup while keeping readable text and heading folds."""
    if not text:
        return ""
    cleaned = html.unescape(str(text))
    cleaned = _MD_CODE_BLOCK_RE.sub(" ", cleaned)
    cleaned = _MD_IMAGE_RE.sub(lambda m: f" {m.group(1)} " if m.group(1) else " ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _MEDIA_PATH_RE.sub(" ", cleaned)
    cleaned = _MD_INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_BOLD_RE.sub(r"\1", cleaned)
    cleaned = _MD_UNDERSCORE_BOLD_RE.sub(r"\1", cleaned)
    cleaned = _MD_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = _MD_UNDERSCORE_ITALIC_RE.sub(r"\1", cleaned)
    cleaned = _MD_STRIKE_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub(lambda m: m.group(1).rstrip() + _HEADING_SENTINEL, cleaned)
    cleaned = _MD_BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _MD_LIST_ITEM_RE.sub("", cleaned)
    cleaned = _MD_HR_RE.sub("", cleaned)
    cleaned = _MD_TABLE_PIPE_RE.sub("; ", cleaned)
    cleaned = _VARIATION_SELECTOR_RE.sub("", _EMOJI_RE.sub(" ", cleaned))
    return cleaned


def _normalize_temperature_ranges(text: str) -> str:
    num = r"([-+\u2212]?\d+(?:\.\d+)?)"
    out = text
    for unit, word in _DEGREE_UNITS:
        out = re.sub(
            r"(?<!\w)" + num + r"\s*[\u2013\u2014-]\s*" + num + r"\s*°\s*" + unit + r"\b",
            lambda m, w=word: (
                f"{m.group(1).replace(chr(0x2212), '-')} to "
                f"{m.group(2).replace(chr(0x2212), '-')} degrees {w}"
            ),
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            num + r"\s*°\s*" + unit + r"\b",
            lambda m, w=word: f"{m.group(1).replace(chr(0x2212), '-')} degrees {w}",
            out,
            flags=re.IGNORECASE,
        )
    return out


def normalize_symbols_for_tts(text: str) -> str:
    """Expand clinical/physical units, percentages, temperatures, and currency symbols."""
    if not text:
        return ""
    out = _normalize_temperature_ranges(text)
    for pattern, spoken in _UNIT_WORDS:
        out = re.sub(
            rf"(?<=\d)\s*{pattern}\b",
            f" {spoken}",
            out,
            flags=re.IGNORECASE,
        )
    out = re.sub(r"(?<=\d)\s*%", " percent", out)
    for pattern, spoken, flags in _CURRENCY_WORDS:
        out = re.sub(rf"{pattern}(?=\d)", spoken, out, flags=flags)
    out = out.replace("→", " to ").replace("->", " to ").replace("≥", ">=").replace("≤", "<=")
    return out


def prune_dense_identifiers(text: str) -> str:
    """Drop UUIDs, chunk citations, long hashes, and dense snake/code tokens."""
    if not text:
        return ""
    out = _CHUNK_CITATION_RE.sub(" ", text)
    out = _UUID_RE.sub(" ", out)
    out = _HEX_HASH_RE.sub(" ", out)
    out = _DENSE_IDENT_RE.sub(" ", out)
    return out


def smooth_whitespace_for_tts(text: str) -> str:
    """Fold heading sentinels into sentences and normalize spacing/punctuation."""
    if not text:
        return ""
    out = re.sub(re.escape(_HEADING_SENTINEL) + r"\s*\n+", ", ", text)
    out = out.replace(_HEADING_SENTINEL, ", ")
    out = re.sub(r"[ \t]*\n[ \t]*", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([.,!?;:。！？；：])", r"\1", out)
    out = re.sub(r"([,;:])(?:\s*[,;:]){1,}", r"\1", out)
    return out.strip()


def prepare_spoken_text(
    text: str,
    *,
    strip_identifiers: bool = True,
    expand_symbols: bool = True,
) -> str:
    """Full deterministic Markdown -> spoken script normalization pipeline."""
    if not text:
        return ""
    out = strip_markdown_for_tts(text)
    if strip_identifiers:
        out = prune_dense_identifiers(out)
    if expand_symbols:
        out = normalize_symbols_for_tts(out)
    return smooth_whitespace_for_tts(out)
