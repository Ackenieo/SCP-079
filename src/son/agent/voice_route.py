"""Voice turn routing (STT -> AgentCore -> TTS) in companion mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from son.speech.base import STTProvider, TTSProvider


@dataclass(frozen=True)
class VoiceTurnResult:
    transcript: str
    response_text: str
    output_audio_path: str
    bytes_written: int
    turn_result: Any


class VoiceTurnRouter:
    """Orchestrates speech-to-text -> AgentCore turn -> text-to-speech."""

    def __init__(self, agent: Any, stt: STTProvider, tts: TTSProvider) -> None:
        if getattr(agent, "mode", "companion") != "companion":
            raise RuntimeError("VoiceTurnRouter is only available in companion mode")
        self.agent = agent
        self.stt = stt
        self.tts = tts

    def handle_audio_turn(
        self,
        input_audio_path: str | Path,
        output_audio_path: str | Path,
        *,
        language: str = "",
        voice: str = "alloy",
    ) -> VoiceTurnResult:
        stt_res = self.stt.transcribe(input_audio_path, language=language)
        turn = self.agent.run_turn(stt_res.text)
        tts_res = self.tts.synthesize(turn.final_response, output_audio_path, voice=voice)
        return VoiceTurnResult(
            transcript=stt_res.text,
            response_text=turn.final_response,
            output_audio_path=tts_res.audio_path,
            bytes_written=tts_res.bytes_written,
            turn_result=turn,
        )
