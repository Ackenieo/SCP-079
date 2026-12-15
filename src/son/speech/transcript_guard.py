"""Pure-text transcript safety guards: Whisper hallucination filter, stop phrases, and TTS echo guard."""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence

WHISPER_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        "thank you",
        "thanks for watching",
        "subscribe to my channel",
        "like and subscribe",
        "please subscribe",
        "thank you for watching",
        "bye",
        "you",
        "the end",
        "thank you very much",
        "subtitle by amara.org",
        "sous-titres",
        "sous-titres réalisés par la communauté d'amara.org",
        "sottotitoli creati dalla comunità amara.org",
        "untertitel von stephanie geiges",
        "amara.org",
        "www.mooji.org",
        "продолжение следует",
        "ご視聴ありがとうございました",
        "谢谢",
        "谢谢观看",
        "感谢观看",
        "请订阅我的频道",
        "字幕由 amara.org 社区提供",
    }
)

_HALLUCINATION_REPEAT_RE = re.compile(
    r"^(?:thank you|thanks|bye|you|ok|okay|the end|谢谢|感谢|拜拜|[.\s,!。！？，、])+$",
    flags=re.IGNORECASE,
)

DEFAULT_VOICE_STOP_PHRASES: tuple[str, ...] = ("stop", "停止", "退出语音")

DEFAULT_TTS_ECHO_THRESHOLD = 0.6
MIN_FRAGMENT_LENGTH_FOR_ECHO = 10

_STRIP_PUNCT_CHARS = ".,!?;:\"' \t\r\n。！？；：、“”‘’（）()"


def is_whisper_hallucination(transcript: str) -> bool:
    """Return True when *transcript* is empty or matches known silent Whisper hallucinations."""
    cleaned = (transcript or "").strip().lower()
    if not cleaned:
        return True
    bare = cleaned.rstrip(".!。！？")
    if bare in WHISPER_HALLUCINATIONS:
        return True
    return bool(_HALLUCINATION_REPEAT_RE.match(cleaned))


def is_voice_stop_phrase(
    transcript: str,
    stop_phrases: Sequence[str] | None = None,
) -> bool:
    """Strict whole-utterance match so 'stop doing that' still reaches the agent."""
    if not transcript:
        return False
    cleaned = transcript.strip().lower().strip(_STRIP_PUNCT_CHARS)
    if not cleaned:
        return False
    phrases = (
        tuple(p.strip().lower() for p in stop_phrases if isinstance(p, str) and p.strip())
        if stop_phrases is not None
        else DEFAULT_VOICE_STOP_PHRASES
    )
    return cleaned in phrases


def normalize_for_echo_compare(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def is_tts_echo(
    transcript: str,
    spoken_text: str,
    *,
    threshold: float = DEFAULT_TTS_ECHO_THRESHOLD,
) -> bool:
    """True when *transcript* matches *spoken_text* (whole string or sliding window fragment)."""
    a = normalize_for_echo_compare(transcript)
    b = normalize_for_echo_compare(spoken_text)
    if not a or not b:
        return False

    def _similar(x: str, y: str) -> bool:
        return difflib.SequenceMatcher(None, x, y).ratio() >= threshold

    if _similar(a, b):
        return True
    if len(a) < MIN_FRAGMENT_LENGTH_FOR_ECHO or len(a) >= len(b):
        return False
    window = len(a)
    return any(_similar(a, b[idx : idx + window]) for idx in range(len(b) - window + 1))


def voice_stop_hint(stop_phrases: Sequence[str] | None = None) -> str:
    """Return one-line hint announcing the first configured stop phrase, or '' when disabled."""
    phrases = (
        tuple(p.strip() for p in stop_phrases if isinstance(p, str) and p.strip())
        if stop_phrases is not None
        else DEFAULT_VOICE_STOP_PHRASES
    )
    if not phrases:
        return ""
    return f'Say "{phrases[0]}" to end the voice chat.'
