"""Local MLX translator powered by Google's TranslateGemma 4B (4-bit) with KV prefix caching & streaming."""

from __future__ import annotations

import copy
import gc
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx

from .config import DEFAULT_TRANSLATE_KEY, TRANSLATE_CATALOG, get_models_root

_SPLIT_SENTINEL = "__GHOSTSUB_SPLIT__"


def build_translategemma_messages(
    text: str,
    source_lang: str = "ja",
    target_lang: str = "ko",
) -> list[dict[str, Any]]:
    """Construct TranslateGemma's official structured chat template payload."""
    src = source_lang.strip().lower()
    if src == "auto" or not src:
        # TranslateGemma requires a concrete ISO language code; default to ja for anime/radio use
        src = "ja"
    dst = target_lang.strip().lower() or "ko"
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": src,
                    "target_lang_code": dst,
                    "text": text,
                }
            ],
        }
    ]


def clean_translation_output(raw: str) -> str:
    """Strip Gemma turn markers and excess whitespace."""
    cleaned = raw.replace("<end_of_turn>", "").replace("<eos>", "").strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return " ".join(lines)


def compute_max_tokens(text: str, *, min_tokens: int = 24, hard_cap: int = 96) -> int:
    """Estimate a tight upper bound on translation tokens to prevent runaway loops."""
    cleaned = text.strip()
    if not cleaned:
        return min_tokens
    cjk_count = sum(1 for ch in cleaned if "\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7a3")
    is_cjk_heavy = (cjk_count / len(cleaned)) >= 0.3
    est = int(len(cleaned) * (2.6 if is_cjk_heavy else 1.4)) + 14
    return max(min_tokens, min(hard_cap, est))


class LocalTranslator:
    """Lazy-loaded TranslateGemma 4B 4-bit MLX engine with KV-cached prefix & streaming."""

    def __init__(self, model_key: str = DEFAULT_TRANSLATE_KEY, models_root: Path | None = None) -> None:
        self.models_root = models_root if models_root is not None else get_models_root()
        self.model_key = model_key
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_path: Path | None = None
        # (src, dst) -> (base_kv_cache, suffix_str)
        self._prefix_caches: dict[tuple[str, str], tuple[Any, str]] = {}

    def is_installed(self) -> bool:
        spec = TRANSLATE_CATALOG.get(self.model_key)
        return bool(spec and spec.is_ready(self.models_root))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        if self._model is not None:
            return True
        spec = TRANSLATE_CATALOG.get(self.model_key)
        if spec is None or not spec.is_ready(self.models_root):
            return False

        from mlx_lm import load as load_lm

        resolved = spec.local_path(self.models_root).resolve()
        self._model, self._tokenizer = load_lm(str(resolved))
        # TranslateGemma terminates turns with <end_of_turn> (id 106), which mlx-lm
        # does not always register in eos_token_ids automatically.
        if hasattr(self._tokenizer, "add_eos_token"):
            self._tokenizer.add_eos_token("<end_of_turn>")
        self._prefix_caches.clear()
        self._loaded_path = resolved
        return True

    def unload(self) -> None:
        if self._model is not None or self._tokenizer is not None or self._prefix_caches:
            self._prefix_caches.clear()
            self._model = None
            self._tokenizer = None
            self._loaded_path = None
            gc.collect()
            mx.clear_cache()

    def _get_prefix_cache(self, source_lang: str, target_lang: str) -> tuple[Any, str] | None:
        src = source_lang.strip().lower()
        if src == "auto" or not src:
            src = "ja"
        dst = target_lang.strip().lower() or "ko"
        key = (src, dst)
        if key in self._prefix_caches:
            return self._prefix_caches[key]

        try:
            from mlx_lm.models.cache import make_prompt_cache

            msgs = build_translategemma_messages(_SPLIT_SENTINEL, source_lang=src, target_lang=dst)
            full = self._tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            if _SPLIT_SENTINEL not in full:
                return None
            prefix, suffix = full.split(_SPLIT_SENTINEL, 1)
            prefix_ids = self._tokenizer.encode(prefix)
            cache = make_prompt_cache(self._model)
            self._model(mx.array([prefix_ids]), cache=cache)
            mx.eval([c.state for c in cache])
            self._prefix_caches[key] = (cache, suffix)
            return self._prefix_caches[key]
        except Exception:
            return None

    def translate_stream(
        self,
        text: str,
        *,
        source_lang: str = "ja",
        target_lang: str = "ko",
        max_tokens: int | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[str, bool, int]]:
        """Yield ``(accumulated_text, is_done, elapsed_ms)`` as Korean tokens stream in."""
        cleaned_in = text.strip()
        if not cleaned_in:
            return
        if source_lang.strip().lower() == target_lang.strip().lower():
            yield cleaned_in, True, 0
            return
        if not self.load():
            return

        token_budget = max_tokens if max_tokens is not None else compute_max_tokens(cleaned_in)

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        cached = self._get_prefix_cache(source_lang, target_lang)
        if cached is not None:
            base_cache, suffix = cached
            prompt_cache = copy.deepcopy(base_cache)
            prompt: Any = self._tokenizer.encode(cleaned_in + suffix, add_special_tokens=False)
        else:
            prompt_cache = None
            messages = build_translategemma_messages(cleaned_in, source_lang=source_lang, target_lang=target_lang)
            try:
                prompt = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                prompt = (
                    f"Translate from {source_lang} to {target_lang}. "
                    f"Output only the natural translation:\n{cleaned_in}\n"
                )

        t0 = time.perf_counter()
        sampler = make_sampler(temp=0.0)
        acc = ""
        last_emit_t = t0
        last_emitted = ""

        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "max_tokens": token_budget,
            "sampler": sampler,
        }
        if prompt_cache is not None:
            kwargs["prompt_cache"] = prompt_cache

        for resp in stream_generate(self._model, self._tokenizer, **kwargs):
            if should_abort is not None and should_abort():
                return
            piece = resp.text
            if not piece:
                continue
            acc += piece
            if "<end_of_turn>" in acc or "<eos>" in acc:
                break
            now = time.perf_counter()
            if (now - last_emit_t) >= 0.06:
                cleaned = clean_translation_output(acc)
                if cleaned and cleaned != last_emitted:
                    last_emitted = cleaned
                    last_emit_t = now
                    yield cleaned, False, int(round((now - t0) * 1000))

        final_text = clean_translation_output(acc)
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        if final_text:
            yield final_text, True, elapsed_ms

    def translate(
        self,
        text: str,
        *,
        source_lang: str = "ja",
        target_lang: str = "ko",
        max_tokens: int | None = None,
    ) -> tuple[str, int]:
        """Translate a short utterance and return ``(translated, latency_ms)``."""
        result = ""
        elapsed = 0
        for partial_text, is_done, ms in self.translate_stream(
            text,
            source_lang=source_lang,
            target_lang=target_lang,
            max_tokens=max_tokens,
        ):
            result = partial_text
            elapsed = ms
            if is_done:
                break
        return result, elapsed
