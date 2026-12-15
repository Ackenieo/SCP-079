"""Companion-only VoiceChatSession combining VAD, hallucination/echo/stop guards, and AgentCore."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from son.speech.base import STTProvider, StreamingTTSProvider, TTSProvider
from son.speech.synthesis.delivery import wrap_pcm_as_wav
from son.speech.synthesis.streaming import (
    SPEECH_INTERRUPTED_NOTE,
    SentenceChunker,
    SpeakerPlaybackPipeline,
    SyncToStreamAdapter,
    take_speech_interrupted,
)
from son.speech.synthesis.text_normalize import prepare_spoken_text
from son.speech.transcript_guard import is_tts_echo, is_voice_stop_phrase, is_whisper_hallucination
from son.speech.transcription.transcriber import SpeechTranscriber
from son.speech.voice.vad import VoiceActivityDetector

VoiceTurnStatus = Literal["completed", "ignored_hallucination", "ignored_echo", "stopped", "empty"]


@dataclass(frozen=True)
class VoiceChatTurnOutcome:
    status: VoiceTurnStatus
    transcript: str = ""
    response_text: str = ""
    spoken_text: str = ""
    output_audio_path: str = ""
    interrupted_previous: bool = False


class VoiceChatSession:
    """Full-duplex-safe voice chat loop gated strictly to ``companion`` mode."""

    def __init__(
        self,
        agent: Any,
        stt: SpeechTranscriber | STTProvider,
        tts: TTSProvider | StreamingTTSProvider | None = None,
        *,
        vad: VoiceActivityDetector | None = None,
        stop_phrases: Sequence[str] | None = None,
        echo_threshold: float = 0.6,
        sample_rate: int = 16000,
        voice: str = "alloy",
        language: str = "",
        audio_sink: Callable[[bytes, int], Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        if getattr(agent, "mode", "companion") != "companion":
            raise RuntimeError("VoiceChatSession is only available in companion mode")
        self.agent = agent
        self.transcriber = stt if isinstance(stt, SpeechTranscriber) else SpeechTranscriber(provider=stt)
        self.tts = tts
        self.vad = vad or VoiceActivityDetector(sample_rate=sample_rate)
        self.stop_phrases = tuple(stop_phrases) if stop_phrases is not None else None
        self.echo_threshold = float(echo_threshold)
        self.sample_rate = int(sample_rate)
        self.voice = voice
        self.language = language
        self.audio_sink = audio_sink
        self.output_dir = Path(output_dir) if output_dir else None
        self.stopped = False
        self.last_spoken_text = ""
        self._turn_index = 0

    def handle_pcm_utterance(
        self,
        pcm_bytes: bytes,
        *,
        output_audio_path: str | Path | None = None,
    ) -> VoiceChatTurnOutcome:
        """Transcribe captured PCM bytes, enforce guards, execute AgentCore turn, and synthesize."""
        if not pcm_bytes:
            return VoiceChatTurnOutcome(status="empty")
        wav_bytes = wrap_pcm_as_wav(pcm_bytes, sample_rate=self.sample_rate, channels=1, sample_width=2)
        with tempfile.TemporaryDirectory(prefix="son_voice_in_") as tmp_dir:
            in_path = Path(tmp_dir) / "utterance.wav"
            in_path.write_bytes(wav_bytes)
            return self.handle_audio_file(in_path, output_audio_path=output_audio_path)

    def handle_audio_file(
        self,
        input_audio_path: str | Path,
        *,
        output_audio_path: str | Path | None = None,
    ) -> VoiceChatTurnOutcome:
        """Run one voice turn from an existing audio file."""
        env = self.transcriber.transcribe(
            input_audio_path,
            language=self.language,
            filter_hallucinations=True,
        )
        if not env.success or env.filtered or is_whisper_hallucination(env.text):
            return VoiceChatTurnOutcome(status="ignored_hallucination", transcript=env.text)

        transcript = env.text.strip()
        if self.last_spoken_text and is_tts_echo(
            transcript,
            self.last_spoken_text,
            threshold=self.echo_threshold,
        ):
            return VoiceChatTurnOutcome(status="ignored_echo", transcript=transcript)

        if is_voice_stop_phrase(transcript, self.stop_phrases):
            self.stopped = True
            return VoiceChatTurnOutcome(status="stopped", transcript=transcript)

        interrupted = take_speech_interrupted()
        prompt_text = f"{SPEECH_INTERRUPTED_NOTE}\n{transcript}" if interrupted else transcript
        turn = self.agent.run_turn(prompt_text)
        response_text = str(getattr(turn, "final_response", "") or "")
        spoken_text = prepare_spoken_text(response_text)
        self.last_spoken_text = spoken_text or response_text
        self._turn_index += 1

        written_path = ""
        if self.tts is not None and (spoken_text or response_text):
            speak_payload = spoken_text or response_text
            if isinstance(self.tts, StreamingTTSProvider):
                self._speak_streaming(self.tts, speak_payload)
            elif self.audio_sink is not None:
                self._speak_streaming(SyncToStreamAdapter(self.tts), speak_payload)
            elif output_audio_path is not None or self.output_dir is not None:
                target = (
                    Path(output_audio_path)
                    if output_audio_path is not None
                    else Path(self.output_dir) / f"reply_{self._turn_index:04d}.mp3"  # type: ignore[arg-type]
                )
                tts_res = self.tts.synthesize(speak_payload, target, voice=self.voice)
                written_path = tts_res.audio_path

        return VoiceChatTurnOutcome(
            status="completed",
            transcript=transcript,
            response_text=response_text,
            spoken_text=spoken_text,
            output_audio_path=written_path,
            interrupted_previous=interrupted,
        )

    def run_frame_stream(self, frames: Iterable[bytes]) -> list[VoiceChatTurnOutcome]:
        """Feed PCM frames through VAD and execute turns until stream ends or stop phrase hits."""
        outcomes: list[VoiceChatTurnOutcome] = []
        for frame in frames:
            if self.stopped:
                break
            utterance = self.vad.feed(frame)
            if utterance is None:
                continue
            outcome = self.handle_pcm_utterance(utterance)
            outcomes.append(outcome)
            if outcome.status == "stopped":
                break
        if not self.stopped:
            tail = self.vad.flush()
            if tail:
                outcomes.append(self.handle_pcm_utterance(tail))
        return outcomes

    def _speak_streaming(self, streamer: StreamingTTSProvider, text: str) -> None:
        chunker = SentenceChunker(min_len=8)
        sentences = chunker.feed(text) + chunker.flush()
        if self.audio_sink is not None:
            pipe = SpeakerPlaybackPipeline(
                streamer,
                voice=self.voice,
                min_len=8,
                audio_sink=self.audio_sink,
            )
            for s in sentences:
                pipe.feed_delta(s + " ")
            pipe.finish()
        else:
            for s in sentences:
                for _ in streamer.stream(s, voice=self.voice):
                    pass
