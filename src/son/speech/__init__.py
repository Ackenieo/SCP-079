"""Speech TTS and STT package."""

from son.speech.base import STTProvider, STTResult, TTSProvider, TTSResult
from son.speech.providers import LocalCLISTT, LocalCLITTS, OpenAICompatSTT, OpenAICompatTTS
from son.speech.tool import register_speech_tools

__all__ = [
    "TTSProvider",
    "STTProvider",
    "TTSResult",
    "STTResult",
    "OpenAICompatTTS",
    "OpenAICompatSTT",
    "LocalCLITTS",
    "LocalCLISTT",
    "register_speech_tools",
]
