"""Pluggable local MLX translator (TranslateGemma 4B / HY-MT 1.8B / Qwen3 1.7B) with KV prefix caching & streaming."""

from __future__ import annotations

import copy
import gc
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx

from .config import DEFAULT_TRANSLATE_KEY, TRANSLATE_CATALOG, get_models_root, installed_model_keys

_SPLIT_SENTINEL = "__GHOSTSUB_SPLIT__"
_STOP_MARKERS = ("<end_of_turn>", "<eos>", "<|im_end|>", "<|eos|>", "<|extra_0|>")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

LANG_NAMES_EN: dict[str, str] = {
    "ja": "Japanese",
    "en": "English",
    "ko": "Korean",
    "zh": "Chinese",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ar": "Arabic",
    "nl": "Dutch",
    "pl": "Polish",
    "vi": "Vietnamese",
    "el": "Greek",
}

LANG_NAMES_ZH: dict[str, str] = {
    "ja": "日语",
    "en": "英语",
    "ko": "韩语",
    "zh": "中文",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
    "it": "意大利语",
    "pt": "葡萄牙语",
    "ar": "阿拉伯语",
    "nl": "荷兰语",
    "pl": "波兰语",
    "vi": "越南语",
    "el": "希腊语",
}


def _normalize_lang(code: str, default: str) -> str:
    norm = code.strip().lower()
    if not norm or norm == "auto":
        return default
    return norm


def detect_source_language(text: str, fallback: str = "en") -> str:
    """Heuristic script-based language detection used when STT language is 'auto'."""
    hangul = 0
    kana = 0
    han = 0
    latin = 0
    for ch in text:
        if "\uac00" <= ch <= "\ud7a3" or "\u3131" <= ch <= "\u318e":
            hangul += 1
        elif "\u3040" <= ch <= "\u30ff":
            kana += 1
        elif "\u4e00" <= ch <= "\u9fff":
            han += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            latin += 1
    if hangul >= 2 and hangul >= kana and hangul >= latin:
        return "ko"
    if kana >= 1:
        return "ja"
    if han >= 2 and han >= latin:
        return "zh"
    if latin >= 2:
        return "en"
    return fallback


def build_translategemma_messages(
    text: str,
    source_lang: str = "ja",
    target_lang: str = "ko",
) -> list[dict[str, Any]]:
    """Construct TranslateGemma's official structured chat template payload."""
    src = _normalize_lang(source_lang, "ja")
    dst = _normalize_lang(target_lang, "ko")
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


def build_hymt_messages(
    text: str,
    source_lang: str = "ja",
    target_lang: str = "ko",
) -> list[dict[str, Any]]:
    """Construct Tencent HY-MT1.5's official prompt template."""
    src = _normalize_lang(source_lang, "ja")
    dst = _normalize_lang(target_lang, "ko")
    if src == "zh" or dst == "zh":
        target_zh = LANG_NAMES_ZH.get(dst, LANG_NAMES_EN.get(dst, dst))
        content = f"将以下文本翻译为{target_zh}，注意只需要输出翻译后的结果，不要额外解释：\n{text}"
    else:
        target_en = LANG_NAMES_EN.get(dst, dst)
        content = (
            f"Translate the following segment into {target_en}, without additional explanation.\n\n"
            f"{text}"
        )
    return [{"role": "user", "content": content}]


def build_qwen3_messages(
    text: str,
    source_lang: str = "ja",
    target_lang: str = "ko",
) -> list[dict[str, Any]]:
    """Construct a compact direct-translation prompt for Qwen3 (thinking disabled)."""
    src = source_lang.strip().lower()
    dst = _normalize_lang(target_lang, "ko")
    target_en = LANG_NAMES_EN.get(dst, dst)
    if src in LANG_NAMES_EN:
        src_en = LANG_NAMES_EN[src]
        content = (
            f"Translate the following {src_en} text into natural {target_en}. "
            f"Output only the translation.\n\n{text}"
        )
    else:
        content = (
            f"Translate the following text into natural {target_en}. "
            f"Output only the translation.\n\n{text}"
        )
    return [{"role": "user", "content": content}]


def build_messages_for_style(
    prompt_style: str,
    text: str,
    source_lang: str = "ja",
    target_lang: str = "ko",
) -> list[dict[str, Any]]:
    """Dispatch message construction based on model catalog prompt_style."""
    style = prompt_style.strip().lower()
    if style == "hy-mt":
        return build_hymt_messages(text, source_lang=source_lang, target_lang=target_lang)
    if style == "qwen3":
        return build_qwen3_messages(text, source_lang=source_lang, target_lang=target_lang)
    return build_translategemma_messages(text, source_lang=source_lang, target_lang=target_lang)


def clean_translation_output(raw: str) -> str:
    """Strip model turn markers, stray <think> tags, and excess whitespace."""
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    for marker in _STOP_MARKERS:
        cleaned = cleaned.replace(marker, "")
    cleaned = cleaned.strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return " ".join(lines)


def compute_max_tokens(text: str, *, min_tokens: int = 24, hard_cap: int = 256) -> int:
    """Estimate a tight upper bound on translation tokens to prevent runaway loops."""
    cleaned = text.strip()
    if not cleaned:
        return min_tokens
    cjk_count = sum(1 for ch in cleaned if "\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7a3")
    is_cjk_heavy = (cjk_count / len(cleaned)) >= 0.3
    est = int(len(cleaned) * (2.6 if is_cjk_heavy else 1.4)) + 14
    return max(min_tokens, min(hard_cap, est))


class LocalTranslator:
    """Lazy-loaded pluggable MLX translation engine with KV-cached prefix & streaming."""

    def __init__(self, model_key: str = DEFAULT_TRANSLATE_KEY, models_root: Path | None = None) -> None:
        self.models_root = models_root if models_root is not None else get_models_root()
        self.model_key = model_key if model_key in TRANSLATE_CATALOG else DEFAULT_TRANSLATE_KEY
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_path: Path | None = None
        # (model_key, src, dst) -> (base_kv_cache, suffix_str)
        self._prefix_caches: dict[tuple[str, str, str], tuple[Any, str]] = {}

    def installed_keys(self) -> list[str]:
        return installed_model_keys(TRANSLATE_CATALOG, self.models_root)

    def resolve_installed_key(self, preferred: str | None = None) -> str | None:
        key = preferred or self.model_key
        spec = TRANSLATE_CATALOG.get(key)
        if spec and spec.is_ready(self.models_root):
            return key
        for fb_key in TRANSLATE_CATALOG:
            if TRANSLATE_CATALOG[fb_key].is_ready(self.models_root):
                return fb_key
        return None

    def is_installed(self, model_key: str | None = None) -> bool:
        key = model_key or self.model_key
        spec = TRANSLATE_CATALOG.get(key)
        return bool(spec and spec.is_ready(self.models_root))

    @property
    def prompt_style(self) -> str:
        spec = TRANSLATE_CATALOG.get(self.model_key)
        return spec.prompt_style if spec else "translategemma"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, model_key: str | None = None) -> bool:
        target_key = model_key or self.model_key
        spec = TRANSLATE_CATALOG.get(target_key)
        if spec is None or not spec.is_ready(self.models_root):
            return False

        resolved = spec.local_path(self.models_root).resolve()
        if self._model is not None and self._loaded_path == resolved and self.model_key == target_key:
            return True

        self.unload()
        from mlx_lm import load as load_lm

        self._model, self._tokenizer = load_lm(str(resolved))
        self.model_key = target_key
        # TranslateGemma terminates turns with <end_of_turn> (id 106), which mlx-lm
        # does not always register in eos_token_ids automatically.
        if spec.prompt_style == "translategemma" and hasattr(self._tokenizer, "add_eos_token"):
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

    def _apply_template(self, messages: list[dict[str, Any]]) -> str:
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.prompt_style == "qwen3":
            try:
                return self._tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
            except TypeError:
                pass
        return self._tokenizer.apply_chat_template(messages, **kwargs)

    def _get_prefix_cache(self, source_lang: str, target_lang: str) -> tuple[Any, str] | None:
        src = _normalize_lang(source_lang, "ja")
        dst = _normalize_lang(target_lang, "ko")
        key = (self.model_key, src, dst)
        if key in self._prefix_caches:
            return self._prefix_caches[key]

        try:
            from mlx_lm.models.cache import make_prompt_cache

            msgs = build_messages_for_style(
                self.prompt_style,
                _SPLIT_SENTINEL,
                source_lang=src,
                target_lang=dst,
            )
            full = self._apply_template(msgs)
            if _SPLIT_SENTINEL not in full:
                return None
            prefix, suffix = full.split(_SPLIT_SENTINEL, 1)
            # Avoid double <bos> when apply_chat_template already prepended bos_token
            bos = getattr(self._tokenizer, "bos_token", None)
            add_special = not (isinstance(bos, str) and bos and prefix.startswith(bos))
            prefix_ids = self._tokenizer.encode(prefix, add_special_tokens=add_special)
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
        """Yield ``(accumulated_text, is_done, elapsed_ms)`` as translated tokens stream in."""
        cleaned_in = text.strip()
        if not cleaned_in:
            return
        src_norm = source_lang.strip().lower()
        dst_norm = _normalize_lang(target_lang, "ko")
        if not src_norm or src_norm == "auto":
            effective_src = detect_source_language(cleaned_in, fallback="en")
        else:
            effective_src = src_norm
        if effective_src == dst_norm:
            yield cleaned_in, True, 0
            return
        if not self.load():
            return

        token_budget = max_tokens if max_tokens is not None else compute_max_tokens(cleaned_in)

        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        cached = self._get_prefix_cache(effective_src, dst_norm)
        if cached is not None:
            base_cache, suffix = cached
            prompt_cache = copy.deepcopy(base_cache)
            prompt: Any = self._tokenizer.encode(cleaned_in + suffix, add_special_tokens=False)
        else:
            prompt_cache = None
            messages = build_messages_for_style(
                self.prompt_style,
                cleaned_in,
                source_lang=effective_src,
                target_lang=dst_norm,
            )
            try:
                prompt = self._apply_template(messages)
            except Exception:
                prompt = (
                    f"Translate from {effective_src} to {dst_norm}. "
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
            if any(marker in acc for marker in _STOP_MARKERS):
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
