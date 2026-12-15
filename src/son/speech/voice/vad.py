"""Pure-Python s16le PCM energy computation and ring-buffered Voice Activity Detector (VAD)."""

from __future__ import annotations

import math
from array import array
from collections import deque


def pcm_rms(pcm_bytes: bytes) -> float:
    """Compute root-mean-square energy of mono int16 little-endian PCM frames."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    energy = sum(s * s for s in samples)
    return math.sqrt(energy / len(samples))


class VoiceActivityDetector:
    """Stateful pre-roll + onset + silence-hangtime VAD emitting complete utterance PCM buffers."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        rms_threshold: float = 300.0,
        onset_frames: int = 2,
        silence_duration_s: float = 1.2,
        pre_roll_s: float = 0.4,
        max_utterance_s: float = 60.0,
    ) -> None:
        self.sample_rate = max(1000, int(sample_rate))
        self.frame_ms = max(5, int(frame_ms))
        self.rms_threshold = float(rms_threshold)
        self.onset_frames = max(1, int(onset_frames))
        self._frame_sec = self.frame_ms / 1000.0
        self._silence_limit = max(1, math.ceil(float(silence_duration_s) / self._frame_sec))
        self._max_frames = max(1, math.ceil(float(max_utterance_s) / self._frame_sec))
        pre_roll_count = max(0, math.ceil(float(pre_roll_s) / self._frame_sec))
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_count)
        self._onset_buf: list[bytes] = []
        self._active_frames: list[bytes] = []
        self._in_speech = False
        self._silence_streak = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._pre_roll.clear()
        self._onset_buf.clear()
        self._active_frames.clear()
        self._in_speech = False
        self._silence_streak = 0

    def feed(self, pcm_frame: bytes) -> bytes | None:
        """Consume one PCM frame; return a complete utterance PCM buffer when speech ends."""
        if not pcm_frame:
            return None
        voiced = pcm_rms(pcm_frame) >= self.rms_threshold

        if not self._in_speech:
            if voiced:
                self._onset_buf.append(pcm_frame)
                if len(self._onset_buf) >= self.onset_frames:
                    self._in_speech = True
                    self._silence_streak = 0
                    self._active_frames.extend(self._pre_roll)
                    self._active_frames.extend(self._onset_buf)
                    self._pre_roll.clear()
                    self._onset_buf.clear()
            else:
                if self._onset_buf:
                    for stale in self._onset_buf:
                        self._pre_roll.append(stale)
                    self._onset_buf.clear()
                self._pre_roll.append(pcm_frame)
            return None

        self._active_frames.append(pcm_frame)
        if voiced:
            self._silence_streak = 0
        else:
            self._silence_streak += 1

        if self._silence_streak >= self._silence_limit or len(self._active_frames) >= self._max_frames:
            utterance = b"".join(self._active_frames)
            self.reset()
            return utterance
        return None

    def flush(self) -> bytes | None:
        """Return any buffered active speech frames immediately and reset detector state."""
        if not self._in_speech or not self._active_frames:
            self.reset()
            return None
        utterance = b"".join(self._active_frames)
        self.reset()
        return utterance
