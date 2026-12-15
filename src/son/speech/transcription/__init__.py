"""Speech transcription (STT) subpackage: audio prep, chunking, streaming, local and cloud backends."""

from son.speech.transcription.audio import (
    find_ffmpeg,
    find_ffprobe,
    prepare_audio_for_stt,
    probe_audio_duration,
    transcode_audio_for_stt,
    validate_audio_file,
)
from son.speech.transcription.chunking import (
    DEFAULT_MAX_UPLOAD_BYTES,
    detect_silence_midpoints,
    exceeds_upload_limit,
    plan_cut_points,
    transcribe_oversized,
    upload_limit,
)
from son.speech.transcription.local import (
    DEFAULT_LOCAL_WHISPER_MODEL,
    CommandSTTProvider,
    LocalWhisperSTT,
    normalize_local_whisper_model,
    normalize_stt_language,
)
from son.speech.transcription.openai_compat import OpenAICompatSTT
from son.speech.transcription.streaming import (
    DEFAULT_OPENAI_STREAMING_MODEL,
    INPUT_SAMPLE_RATE,
    OPENAI_REALTIME_SAMPLE_RATE,
    BaseStreamingSTTSession,
    OpenAIRealtimeSTTSession,
    PCMResampler,
)
from son.speech.transcription.transcriber import SpeechTranscriber, build_stt_provider

__all__ = [
    "find_ffmpeg",
    "find_ffprobe",
    "validate_audio_file",
    "probe_audio_duration",
    "transcode_audio_for_stt",
    "prepare_audio_for_stt",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "upload_limit",
    "exceeds_upload_limit",
    "detect_silence_midpoints",
    "plan_cut_points",
    "transcribe_oversized",
    "OpenAICompatSTT",
    "DEFAULT_LOCAL_WHISPER_MODEL",
    "normalize_stt_language",
    "normalize_local_whisper_model",
    "LocalWhisperSTT",
    "CommandSTTProvider",
    "INPUT_SAMPLE_RATE",
    "OPENAI_REALTIME_SAMPLE_RATE",
    "DEFAULT_OPENAI_STREAMING_MODEL",
    "PCMResampler",
    "BaseStreamingSTTSession",
    "OpenAIRealtimeSTTSession",
    "build_stt_provider",
    "SpeechTranscriber",
]
