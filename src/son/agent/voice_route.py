"""Voice turn routing (STT -> AgentCore -> TTS) in companion mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from son.speech.base import STTProvider, TTSProvider
from son.speech.synthesis.streaming import SPEECH_INTERRUPTED_NOTE, take_speech_interrupted
from son.speech.synthesis.text_normalize import prepare_spoken_text
from son.speech.transcript_guard import is_voice_stop_phrase, is_whisper_hallucination


@dataclass(frozen=True)
class VoiceTurnResult:
    transcript: str
    response_text: str
    output_audio_path: str
    bytes_written: int
    turn_result: Any
    stopped: bool = False
    filtered_hallucination: bool = False


class VoiceTurnRouter:
    """Orchestrates speech-to-text -> guards -> AgentCore turn -> text-to-speech."""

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
        filter_hallucinations: bool = False,
        normalize_spoken: bool = False,
        check_stop_phrase: bool = False,
    ) -> VoiceTurnResult:
        stt_res = self.stt.transcribe(input_audio_path, language=language)
        if filter_hallucinations and is_whisper_hallucination(stt_res.text):
            return VoiceTurnResult(
                transcript=stt_res.text,
                response_text="",
                output_audio_path="",
                bytes_written=0,
                turn_result=None,
                filtered_hallucination=True,
            )
        if check_stop_phrase and is_voice_stop_phrase(stt_res.text):
            return VoiceTurnResult(
                transcript=stt_res.text,
                response_text="",
                output_audio_path="",
                bytes_written=0,
                turn_result=None,
                stopped=True,
            )
        prompt = stt_res.text
        if take_speech_interrupted():
            prompt = f"{SPEECH_INTERRUPTED_NOTE}\n{prompt}"
        turn = self.agent.run_turn(prompt)
        spoken = prepare_spoken_text(turn.final_response) if normalize_spoken else turn.final_response
        tts_res = self.tts.synthesize(spoken, output_audio_path, voice=voice)
        return VoiceTurnResult(
            transcript=stt_res.text,
            response_text=turn.final_response,
            output_audio_path=tts_res.audio_path,
            bytes_written=tts_res.bytes_written,
            turn_result=turn,
        )
