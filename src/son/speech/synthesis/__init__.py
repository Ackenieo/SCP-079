"""Speech synthesis (TTS) subpackage: normalization, delivery, streaming, leases, and providers."""

from son.speech.synthesis.delivery import (
    DELIVERY_PROFILES,
    PROVIDER_MAX_TEXT_LENGTH,
    AudioDeliveryProfile,
    concat_audio_files,
    find_ffmpeg,
    get_delivery_profile,
    resolve_max_text_length,
    split_text_for_tts,
    transcode_audio,
    wrap_pcm_as_wav,
)
from son.speech.synthesis.lifecycle import TTSLeaseManager, default_tts_lease_manager
from son.speech.synthesis.local import CommandTTSProvider, LocalPiperTTS
from son.speech.synthesis.openai_compat import OpenAICompatTTS
from son.speech.synthesis.streaming import (
    SPEECH_INTERRUPTED_NOTE,
    OpenAICompatStreamingTTS,
    SentenceChunker,
    SpeakerPlaybackPipeline,
    StreamingTTSRegistry,
    SyncToStreamAdapter,
    align_int16_chunks,
    mark_speech_interrupted,
    streaming_tts_registry,
    take_speech_interrupted,
)
from son.speech.synthesis.text_normalize import (
    normalize_symbols_for_tts,
    prepare_spoken_text,
    prune_dense_identifiers,
    smooth_whitespace_for_tts,
    strip_markdown_for_tts,
)

__all__ = [
    "AudioDeliveryProfile",
    "DELIVERY_PROFILES",
    "PROVIDER_MAX_TEXT_LENGTH",
    "resolve_max_text_length",
    "get_delivery_profile",
    "split_text_for_tts",
    "wrap_pcm_as_wav",
    "find_ffmpeg",
    "transcode_audio",
    "concat_audio_files",
    "strip_markdown_for_tts",
    "normalize_symbols_for_tts",
    "prune_dense_identifiers",
    "smooth_whitespace_for_tts",
    "prepare_spoken_text",
    "SentenceChunker",
    "SPEECH_INTERRUPTED_NOTE",
    "mark_speech_interrupted",
    "take_speech_interrupted",
    "align_int16_chunks",
    "StreamingTTSRegistry",
    "streaming_tts_registry",
    "OpenAICompatStreamingTTS",
    "SyncToStreamAdapter",
    "SpeakerPlaybackPipeline",
    "TTSLeaseManager",
    "default_tts_lease_manager",
    "OpenAICompatTTS",
    "LocalPiperTTS",
    "CommandTTSProvider",
]
