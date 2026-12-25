"""Low-overhead streaming Silero VAD utterance chunker for 16 kHz mono PCM."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .config import SAMPLE_RATE, VAD_SPEC, get_models_root

FRAME_SAMPLES = 512  # 32ms at 16kHz (required by Silero VAD v5)


@dataclass
class UtteranceChunk:
    utterance_id: int
    audio: np.ndarray
    is_final: bool
    duration_s: float
    from_forced_split: bool = False


class SileroProbRunner:
    """Thin stateful wrapper around MLX Silero VAD ``feed()``."""

    def __init__(self, models_root: Path | None = None) -> None:
        from mlx_audio.vad import load as load_vad

        vad_path = VAD_SPEC.local_path(models_root if models_root is not None else get_models_root())
        if not vad_path.is_dir():
            raise FileNotFoundError(f"Silero VAD model not found at {vad_path}")
        self._model = load_vad(str(vad_path.resolve()))
        self._state = self._model.initial_state(batch_size=1, sample_rate=SAMPLE_RATE)

    def reset(self) -> None:
        self._state = self._model.initial_state(batch_size=1, sample_rate=SAMPLE_RATE)

    def __call__(self, frame: np.ndarray) -> float:
        prob, self._state = self._model.feed(
            frame.astype(np.float32, copy=False),
            state=self._state,
            sample_rate=SAMPLE_RATE,
        )
        return float(prob.item())


class StreamingVADBuffer:
    """Segments continuous 16kHz PCM into low-latency partial and final utterances."""

    def __init__(
        self,
        prob_fn: Callable[[np.ndarray], float],
        *,
        speech_threshold: float = 0.45,
        silence_threshold: float = 0.28,
        pre_roll_s: float = 0.20,
        min_speech_s: float = 0.22,
        end_silence_s: float = 0.28,
        min_partial_s: float = 0.50,
        partial_interval_s: float = 0.45,
        long_partial_threshold_s: float = 1.60,
        long_partial_interval_s: float = 0.80,
        max_utterance_s: float = 2.9,
        overlap_tail_s: float = 0.22,
        reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self._prob_fn = prob_fn
        self._reset_fn = reset_fn
        self.speech_threshold = speech_threshold
        self.silence_threshold = silence_threshold
        self.min_speech_frames = max(1, int(round(min_speech_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.end_silence_frames = max(1, int(round(end_silence_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.min_partial_frames = max(1, int(round(min_partial_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.partial_interval_frames = max(1, int(round(partial_interval_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.long_partial_threshold_frames = max(
            1, int(round(long_partial_threshold_s * SAMPLE_RATE / FRAME_SAMPLES))
        )
        self.long_partial_interval_frames = max(
            self.partial_interval_frames,
            int(round(long_partial_interval_s * SAMPLE_RATE / FRAME_SAMPLES)),
        )
        self.max_utterance_frames = max(10, int(round(max_utterance_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.overlap_tail_frames = max(0, int(round(overlap_tail_s * SAMPLE_RATE / FRAME_SAMPLES)))

        pre_roll_frames = max(1, int(round(pre_roll_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
        self._pending = np.empty(0, dtype=np.float32)

        self._active_frames: list[np.ndarray] = []
        self._in_speech = False
        self._silence_run = 0
        self._frames_since_partial = 0
        self._utterance_id = 0
        self._utterance_from_forced_split = False

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pending = np.empty(0, dtype=np.float32)
        self._active_frames.clear()
        self._in_speech = False
        self._silence_run = 0
        self._frames_since_partial = 0
        self._utterance_from_forced_split = False
        if self._reset_fn is not None:
            self._reset_fn()

    def _find_split_index(self, frames: list[np.ndarray]) -> int:
        """Pick the lowest-energy frame in the trailing window for clean forced splits."""
        search_frames = min(len(frames) // 2, max(4, int(round(0.9 * SAMPLE_RATE / FRAME_SAMPLES))))
        if search_frames <= 1:
            return len(frames)
        start = len(frames) - search_frames
        best_idx = len(frames)
        best_energy = float("inf")
        for idx in range(start, len(frames)):
            f = frames[idx]
            energy = float(np.mean(f * f))
            if energy < best_energy:
                best_energy = energy
                best_idx = idx
        return max(self.min_speech_frames, best_idx)

    def push(self, pcm: np.ndarray) -> list[UtteranceChunk]:
        """Feed arbitrary-length 16kHz float32 audio and return emitted utterance chunks."""
        if pcm.size == 0:
            return []
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if self._pending.size > 0:
            arr = np.concatenate((self._pending, arr))

        emitted: list[UtteranceChunk] = []
        offset = 0
        total = arr.size
        while offset + FRAME_SAMPLES <= total:
            frame = arr[offset : offset + FRAME_SAMPLES]
            offset += FRAME_SAMPLES
            prob = self._prob_fn(frame)

            if not self._in_speech:
                self._pre_roll.append(frame)
                if prob >= self.speech_threshold:
                    self._in_speech = True
                    self._utterance_id += 1
                    self._utterance_from_forced_split = False
                    self._active_frames = list(self._pre_roll)
                    self._pre_roll.clear()
                    self._silence_run = 0
                    self._frames_since_partial = 0
            else:
                self._active_frames.append(frame)
                self._frames_since_partial += 1

                if prob < self.silence_threshold:
                    self._silence_run += 1
                else:
                    self._silence_run = 0

                if self._silence_run >= self.end_silence_frames:
                    # Trim excess trailing silence while leaving a slight natural pad
                    keep_end = max(1, len(self._active_frames) - max(0, self._silence_run - 3))
                    if keep_end >= self.min_speech_frames:
                        audio = np.concatenate(self._active_frames[:keep_end])
                        emitted.append(
                            UtteranceChunk(
                                utterance_id=self._utterance_id,
                                audio=audio,
                                is_final=True,
                                duration_s=round(audio.size / SAMPLE_RATE, 3),
                                from_forced_split=self._utterance_from_forced_split,
                            )
                        )
                    self._active_frames.clear()
                    self._in_speech = False
                    self._silence_run = 0
                    self._frames_since_partial = 0
                    self._utterance_from_forced_split = False
                    continue

                if len(self._active_frames) >= self.max_utterance_frames:
                    split_idx = self._find_split_index(self._active_frames)
                    audio = np.concatenate(self._active_frames[:split_idx])
                    emitted.append(
                        UtteranceChunk(
                            utterance_id=self._utterance_id,
                            audio=audio,
                            is_final=True,
                            duration_s=round(audio.size / SAMPLE_RATE, 3),
                            from_forced_split=self._utterance_from_forced_split,
                        )
                    )
                    # Carry remaining speech smoothly into a new utterance
                    tail_start = max(0, split_idx - self.overlap_tail_frames)
                    self._active_frames = self._active_frames[tail_start:]
                    self._utterance_id += 1
                    self._utterance_from_forced_split = True
                    self._silence_run = 0
                    self._frames_since_partial = 0
                    continue

                needed_partial_frames = (
                    self.long_partial_interval_frames
                    if len(self._active_frames) >= self.long_partial_threshold_frames
                    else self.partial_interval_frames
                )
                if (
                    len(self._active_frames) >= self.min_partial_frames
                    and self._frames_since_partial >= needed_partial_frames
                ):
                    audio = np.concatenate(self._active_frames)
                    emitted.append(
                        UtteranceChunk(
                            utterance_id=self._utterance_id,
                            audio=audio,
                            is_final=False,
                            duration_s=round(audio.size / SAMPLE_RATE, 3),
                            from_forced_split=self._utterance_from_forced_split,
                        )
                    )
                    self._frames_since_partial = 0

        self._pending = arr[offset:].copy() if offset < total else np.empty(0, dtype=np.float32)
        return emitted

    def flush(self) -> UtteranceChunk | None:
        """Force-finalize any active speech buffer (e.g. on pause or EOF)."""
        if not self._in_speech or len(self._active_frames) < self.min_speech_frames:
            self.reset()
            return None
        audio = np.concatenate(self._active_frames)
        chunk = UtteranceChunk(
            utterance_id=self._utterance_id,
            audio=audio,
            is_final=True,
            duration_s=round(audio.size / SAMPLE_RATE, 3),
            from_forced_split=self._utterance_from_forced_split,
        )
        self.reset()
        return chunk
