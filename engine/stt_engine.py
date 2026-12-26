"""Lightweight MLX STT wrapper around Cohere Transcribe 2.0 (Nano / 2B)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .config import DEFAULT_STT_KEY, SAMPLE_RATE, STT_CATALOG, get_models_root, installed_model_keys

SUPPORTED_LANGUAGES = {
    "ja",
    "en",
    "ko",
    "zh",
    "fr",
    "de",
    "es",
    "it",
    "pt",
    "ar",
    "nl",
    "pl",
    "vi",
    "el",
}


class STTEngine:
    """Manages local Cohere Transcribe 2.0 MLX inference with minimal latency."""

    def __init__(self, model_key: str = DEFAULT_STT_KEY, models_root: Path | None = None) -> None:
        self.models_root = models_root if models_root is not None else get_models_root()
        self.model_key = model_key
        self._model: Any = None
        self._loaded_path: Path | None = None

    def installed_keys(self) -> list[str]:
        return installed_model_keys(STT_CATALOG, self.models_root)

    def resolve_path(self, model_key: str | None = None) -> Path:
        key = model_key or self.model_key
        if key not in STT_CATALOG:
            raise ValueError(f"Unknown STT model key: {key}")
        spec = STT_CATALOG[key]
        path = spec.local_path(self.models_root)
        if not spec.is_ready(self.models_root):
            # Automatic fallback to any other installed STT model (preferring lighter ones first)
            for fb_key in ("cohere-nano-8bit", "cohere-nano", "cohere-2b"):
                if fb_key == key:
                    continue
                fb_spec = STT_CATALOG.get(fb_key)
                if fb_spec and fb_spec.is_ready(self.models_root):
                    self.model_key = fb_key
                    return fb_spec.local_path(self.models_root)
            raise FileNotFoundError(
                f"STT model '{key}' not found at {path}. "
                f"Run `scripts/setup_models.py --stt {key}` first."
            )
        self.model_key = key
        return path

    def load(self, model_key: str | None = None) -> str:
        target_key = model_key or self.model_key
        path = self.resolve_path(target_key)
        resolved = path.resolve()
        if self._model is not None and self._loaded_path == resolved:
            return self.model_key

        self.unload()
        from mlx_audio.stt import load as load_stt

        self._model = load_stt(str(resolved))
        self._loaded_path = resolved
        return self.model_key

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            self._loaded_path = None
            gc.collect()
            mx.clear_cache()

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        language: str = "ja",
        transcript_mode: str = "clean",
    ) -> tuple[str, int]:
        """Transcribe a 16kHz mono float32 utterance and return ``(text, latency_ms)``."""
        if samples.size < int(0.20 * SAMPLE_RATE):
            return "", 0
        if self._model is None:
            self.load()

        # Normalize very quiet or clipping audio gently; skip pure silence
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-4:
            return "", 0

        lang = language.strip().lower()
        if lang == "auto" or lang not in SUPPORTED_LANGUAGES:
            # Cohere Transcribe 2.0 Nano supports language="auto"; 2B prefers explicit code
            lang_arg = "auto" if "nano" in self.model_key else "ja"
        else:
            lang_arg = lang

        t0 = time.perf_counter()
        out = self._model.generate(
            samples.astype(np.float32, copy=False),
            language=lang_arg,
            transcript_mode=transcript_mode,
            word_timestamps=False,
            sample_rate=SAMPLE_RATE,
        )
        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        text = (getattr(out, "text", None) or "").strip()
        return text, latency_ms
