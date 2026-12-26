"""Low-overhead streaming Silero VAD utterance chunker for 16 kHz mono PCM."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .config import SAMPLE_RATE, VAD_SPEC, get_models_root

FRAME_SAMPLES = 512  # 32ms at 16kHz (required by Silero VAD v5)

# (partial_interval_s, long_partial_interval_s)
VAD_PROFILES: dict[str, tuple[float, float]] = {
    "standard": (0.45, 0.80),
    "eco": (0.85, 1.30),
}

# (end_silence_s, max_utterance_s, overlap_tail_s)
VAD_SEGMENTATION_MODES: dict[str, tuple[float, float, float]] = {
    "sentence": (0.65, 7.5, 0.25),
    "fast": (0.35, 3.5, 0.22),
}


@dataclass
class UtteranceChunk:
    utterance_id: int
    audio: np.ndarray
    is_final: bool
    duration_s: float
    from_forced_split: bool = False


def _conv1d_np(
    x: np.ndarray,
    weight_2d_t: np.ndarray,
    kernel_size: int,
    bias: np.ndarray | None = None,
    stride: int = 1,
    pad: int = 0,
) -> np.ndarray:
    """Fast pure-NumPy 1D convolution for tiny Silero VAD frames (T <= 576)."""
    if pad > 0:
        x = np.pad(x, ((pad, pad), (0, 0)), mode="constant")
    t_len, c_in = x.shape
    out_t = (t_len - kernel_size) // stride + 1
    cols = np.empty((out_t, kernel_size * c_in), dtype=np.float32)
    for t in range(out_t):
        s = t * stride
        cols[t] = x[s : s + kernel_size].reshape(-1)
    out = cols @ weight_2d_t
    if bias is not None:
        out += bias
    return out


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class SileroProbRunner:
    """Pure-NumPy stateful Silero VAD runner (loads MLX safetensors once, zero MLX calls at runtime).

    Keeping VAD completely off MLX guarantees that only the single inference thread ever touches
    MLX/Metal — eliminating global ``mx.stream`` mutation, scheduler stalls, and idle GPU wakeups.
    """

    def __init__(self, models_root: Path | None = None) -> None:
        import mlx.core as mx
        from mlx_audio.vad import load as load_vad

        vad_path = VAD_SPEC.local_path(models_root if models_root is not None else get_models_root())
        if not vad_path.is_dir():
            raise FileNotFoundError(f"Silero VAD model not found at {vad_path}")

        model = load_vad(str(vad_path.resolve()))
        branch = model.vad_16k
        cfg = branch.config

        def to_np(arr: object) -> np.ndarray:
            return np.array(arr.astype(mx.float32), copy=True)  # type: ignore[union-attr]

        self._cutoff = int(cfg.cutoff)
        self._pad = int(cfg.pad)
        self._hop = int(cfg.hop_length)
        self._filter_len = int(cfg.filter_length)
        self._context_size = int(cfg.context_size)

        self._stft_wt = to_np(branch.stft_conv.weight).reshape(cfg.cutoff * 2, -1).T.copy()
        self._c1_wt = to_np(branch.conv1.weight).reshape(128, -1).T.copy()
        self._c1_b = to_np(branch.conv1.bias)
        self._c2_wt = to_np(branch.conv2.weight).reshape(64, -1).T.copy()
        self._c2_b = to_np(branch.conv2.bias)
        self._c3_wt = to_np(branch.conv3.weight).reshape(64, -1).T.copy()
        self._c3_b = to_np(branch.conv3.bias)
        self._c4_wt = to_np(branch.conv4.weight).reshape(128, -1).T.copy()
        self._c4_b = to_np(branch.conv4.bias)
        self._wx_t = to_np(branch.lstm.Wx).T.copy()
        self._wh_t = to_np(branch.lstm.Wh).T.copy()
        self._lstm_b = to_np(branch.lstm.bias)
        self._final_wt = to_np(branch.final_conv.weight).reshape(1, -1).T.copy()
        self._final_b = to_np(branch.final_conv.bias)

        # Release temporary MLX weights immediately before GPU worker thread starts
        del branch, model
        mx.clear_cache()

        self._ctx = np.zeros(self._context_size, dtype=np.float32)
        self._h = np.zeros(128, dtype=np.float32)
        self._c = np.zeros(128, dtype=np.float32)

    def reset(self) -> None:
        self._ctx.fill(0.0)
        self._h.fill(0.0)
        self._c.fill(0.0)

    def __call__(self, frame: np.ndarray) -> float:
        fr = np.asarray(frame, dtype=np.float32).reshape(-1)
        x = np.concatenate((self._ctx, fr))
        self._ctx = x[-self._context_size :].copy()
        if self._pad > 0:
            reflected = x[-2 : -self._pad - 2 : -1]
            x = np.concatenate((x, reflected))

        y = _conv1d_np(x[:, None], self._stft_wt, self._filter_len, None, stride=self._hop, pad=0)
        real = y[:, : self._cutoff]
        imag = y[:, self._cutoff :]
        y = np.sqrt(real * real + imag * imag)

        y = np.maximum(_conv1d_np(y, self._c1_wt, 3, self._c1_b, stride=1, pad=1), 0.0)
        y = np.maximum(_conv1d_np(y, self._c2_wt, 3, self._c2_b, stride=2, pad=1), 0.0)
        y = np.maximum(_conv1d_np(y, self._c3_wt, 3, self._c3_b, stride=2, pad=1), 0.0)
        y = np.maximum(_conv1d_np(y, self._c4_wt, 3, self._c4_b, stride=1, pad=1), 0.0)

        h = self._h
        c = self._c
        hs = np.empty((y.shape[0], 128), dtype=np.float32)
        for t in range(y.shape[0]):
            gates = y[t] @ self._wx_t + h @ self._wh_t + self._lstm_b
            gi, gf, gg, go = np.split(gates, 4)
            c = _sigmoid_np(gf) * c + _sigmoid_np(gi) * np.tanh(gg)
            h = _sigmoid_np(go) * np.tanh(c)
            hs[t] = h
        self._h = h
        self._c = c

        out = _sigmoid_np(np.maximum(hs, 0.0) @ self._final_wt + self._final_b)
        return float(np.mean(out))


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
        end_silence_s: float = 0.65,
        min_partial_s: float = 0.50,
        partial_interval_s: float = 0.45,
        long_partial_threshold_s: float = 1.60,
        long_partial_interval_s: float = 0.80,
        max_utterance_s: float = 7.5,
        overlap_tail_s: float = 0.25,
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
        self.profile = "standard"
        self.segmentation_mode = "sentence"

    def set_profile(self, profile: str) -> str:
        """Switch partial emission cadence between 'standard' and 'eco'."""
        key = profile.strip().lower()
        if key not in VAD_PROFILES:
            key = "standard"
        partial_s, long_partial_s = VAD_PROFILES[key]
        self.partial_interval_frames = max(1, int(round(partial_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.long_partial_interval_frames = max(
            self.partial_interval_frames,
            int(round(long_partial_s * SAMPLE_RATE / FRAME_SAMPLES)),
        )
        self.profile = key
        return key

    def set_segmentation_mode(self, mode: str) -> str:
        """Switch utterance segmentation between 'sentence' (complete thoughts) and 'fast'."""
        key = mode.strip().lower()
        if key not in VAD_SEGMENTATION_MODES:
            key = "sentence"
        end_sil_s, max_utt_s, overlap_s = VAD_SEGMENTATION_MODES[key]
        self.end_silence_frames = max(1, int(round(end_sil_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.max_utterance_frames = max(10, int(round(max_utt_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.overlap_tail_frames = max(0, int(round(overlap_s * SAMPLE_RATE / FRAME_SAMPLES)))
        self.segmentation_mode = key
        return key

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
