#!/usr/bin/env python3
"""GhostSub MLX streaming worker: stdin PCM/CTRL -> stdout JSONL subtitles."""

from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Strictly offline during live inference (models live in ~/Models)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import numpy as np

from .config import (
    DEFAULT_STT_KEY,
    DEFAULT_TRANSLATE_KEY,
    SAMPLE_RATE,
    TRANSLATE_CATALOG,
    get_models_root,
    recommend_hardware_defaults,
)
from .protocol import MSG_CTRL, MSG_PCM, decode_ctrl, decode_pcm, emit_event, read_frame
from .stt_engine import STTEngine
from .translator import LocalTranslator
from .vad_stream import SileroProbRunner, StreamingVADBuffer, UtteranceChunk


_EDGE_PUNCT = " \t\n\r。、.,!?！？「」『』()（）・…"
_CLOSING_WRAP = "\"'”’」』）】)>] \t\n\r"
_TERMINAL_PUNCT = frozenset(".?!。？！…")
_ABBREV_RE = re.compile(
    r"(?:^|[\s(])(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|eg|ie|e\.g|i\.e|u\.s|u\.k|a\.m|p\.m)\.$",
    re.IGNORECASE,
)

PROFILE_CACHE_LIMIT_MB: dict[str, int] = {
    "standard": 256,
    "eco": 128,
}
DEFAULT_IDLE_CACHE_CLEAR_S = 10.0
DEFAULT_PAUSE_UNLOAD_S = 30.0
DEFAULT_IDLE_UNLOAD_S = 180.0
DEFAULT_SENTENCE_FLUSH_TIMEOUT_S = 1.4


def _is_cjk_char(ch: str) -> bool:
    return (
        "\u3040" <= ch <= "\u9fff"
        or "\uac00" <= ch <= "\ud7a3"
        or "\u3000" <= ch <= "\u303f"
        or "\uff00" <= ch <= "\uffef"
    )


def is_sentence_complete(text: str) -> bool:
    """Return True if text ends with genuine sentence-ending punctuation."""
    stripped = text.strip().rstrip(_CLOSING_WRAP)
    if not stripped:
        return False
    if stripped[-1] not in _TERMINAL_PUNCT:
        return False
    if stripped[-1] == "." and _ABBREV_RE.search(stripped):
        return False
    return True


def join_sentence_parts(prev: str, curr: str) -> str:
    """Join consecutive speech fragments cleanly (no extra space for CJK, single space for Latin)."""
    p = prev.rstrip()
    c = curr.lstrip()
    if not p:
        return c
    if not c:
        return p
    if _is_cjk_char(p[-1]) and _is_cjk_char(c[0]):
        return p + c
    return f"{p} {c}"


def _exceeds_sentence_limit(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    cjk_count = sum(1 for ch in cleaned if _is_cjk_char(ch))
    is_cjk = (cjk_count / len(cleaned)) >= 0.3
    return len(cleaned) >= (80 if is_cjk else 180)


def dedup_overlap_prefix(prev_text: str, curr_text: str, *, max_overlap: int = 12) -> str:
    """Remove duplicated boundary prefix caused by forced-split audio overlap."""
    prev_clean = prev_text.rstrip(_EDGE_PUNCT)
    curr_stripped = curr_text.lstrip(_EDGE_PUNCT)
    if not prev_clean or not curr_stripped:
        return curr_text

    # Compare case-insensitively for Latin while matching exact CJK/digits
    prev_cmp = prev_clean.lower()
    curr_cmp = curr_stripped.lower()
    upper = min(max_overlap, len(prev_cmp), len(curr_cmp))

    for n in range(upper, 1, -1):
        suffix = prev_cmp[-n:]
        if curr_cmp.startswith(suffix):
            # Require >= 3 chars for pure ASCII/Latin overlaps to avoid clipping short words
            if suffix.isascii() and n < 3:
                continue
            remainder = curr_stripped[n:].lstrip(" \t、,")
            if remainder.strip(_EDGE_PUNCT):
                return remainder
            return curr_text
    return curr_text


@dataclass
class _ControlAction:
    kind: str
    payload: dict[str, Any]


class LiveWorker:
    """Two-thread worker: fast VAD reader thread + serialized MLX GPU inference thread."""

    def __init__(
        self,
        *,
        stt_model: str = DEFAULT_STT_KEY,
        translate_model: str = DEFAULT_TRANSLATE_KEY,
        language: str = "ja",
        target_language: str = "ko",
        translate_enabled: bool = True,
        translate_partials: bool = False,
        profile: str = "standard",
        segmentation_mode: str = "sentence",
        sentence_flush_timeout_s: float = DEFAULT_SENTENCE_FLUSH_TIMEOUT_S,
        cache_limit_mb: int | None = None,
        idle_cache_clear_s: float = DEFAULT_IDLE_CACHE_CLEAR_S,
        pause_unload_s: float = DEFAULT_PAUSE_UNLOAD_S,
        idle_unload_s: float = DEFAULT_IDLE_UNLOAD_S,
        models_root: Path | None = None,
    ) -> None:
        self.models_root = models_root if models_root is not None else get_models_root()
        self.language = language
        self.target_language = target_language
        self.paused = False
        self._hw_defaults = recommend_hardware_defaults()
        norm_profile = profile.strip().lower()
        if norm_profile == "auto":
            self.profile = self._hw_defaults.profile
        elif norm_profile in PROFILE_CACHE_LIMIT_MB:
            self.profile = norm_profile
        else:
            self.profile = "standard"
        norm_seg = segmentation_mode.strip().lower()
        self.segmentation_mode = norm_seg if norm_seg in ("sentence", "fast") else "sentence"
        self.sentence_flush_timeout_s = float(sentence_flush_timeout_s)
        self._cache_limit_override_mb = cache_limit_mb
        self.idle_cache_clear_s = float(idle_cache_clear_s)
        self.pause_unload_s = float(pause_unload_s)
        self.idle_unload_s = float(idle_unload_s)

        self.stt = STTEngine(model_key=stt_model, models_root=self.models_root)
        self.translator = LocalTranslator(model_key=translate_model, models_root=self.models_root)
        resolved_tr = self.translator.resolve_installed_key(translate_model)
        if resolved_tr is not None:
            self.translator.model_key = resolved_tr
        self.translate_enabled = bool(translate_enabled and self.translator.is_installed())
        self.translate_partials = bool(translate_partials)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._work_queue: queue.Queue[UtteranceChunk | _ControlAction | None] = queue.Queue()

        self._last_partial_text: dict[int, str] = {}
        self._last_partial_tr_time: dict[int, float] = {}
        self._last_partial_tr_len: dict[int, int] = {}
        self._last_final_text: str = ""

        # GPU-thread-owned sentence coalescing & resource lifecycle state
        now = time.monotonic()
        self._pending_id: int | None = None
        self._pending_text: str = ""
        self._pending_updated_t: float = 0.0
        self._last_inference_t: float = now
        self._cache_cleared_for_idle: bool = True
        self._gpu_paused: bool = False
        self._paused_since: float | None = None
        self._translator_sleeping: bool = False

    def _resolve_cache_limit_mb(self) -> int:
        if self._cache_limit_override_mb is not None:
            return max(0, int(self._cache_limit_override_mb))
        env_raw = os.environ.get("GHOSTSUB_MLX_CACHE_MB", "").strip()
        if env_raw:
            try:
                return max(0, int(env_raw))
            except ValueError:
                pass
        return PROFILE_CACHE_LIMIT_MB.get(self.profile, 256)

    def _apply_mlx_cache_limit(self) -> int:
        limit_mb = self._resolve_cache_limit_mb()
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(limit_mb * 1024 * 1024)
        return limit_mb

    def _translate_and_emit(
        self,
        utterance_id: int,
        text: str,
        *,
        is_final: bool,
    ) -> None:
        if not (self.translate_enabled and self.translator.is_installed()):
            return
        try:
            if self._translator_sleeping:
                self.translator.load()
                self._translator_sleeping = False
            abort_fn = None if is_final else (lambda: not self._work_queue.empty())
            last_tr = ""
            for partial_tr, is_done, tr_ms in self.translator.translate_stream(
                text,
                source_lang=self.language,
                target_lang=self.target_language,
                should_abort=abort_fn,
            ):
                if not partial_tr or partial_tr == last_tr:
                    continue
                last_tr = partial_tr
                self._emit(
                    {
                        "type": "translation",
                        "utterance_id": utterance_id,
                        "is_final": bool(is_final and is_done),
                        "translation": partial_tr,
                        "target_language": self.target_language,
                        "latency_ms": tr_ms,
                    }
                )
            if last_tr:
                self._last_partial_tr_time[utterance_id] = time.monotonic()
                self._last_partial_tr_len[utterance_id] = len(text)
        except Exception as exc:
            self._emit({"type": "status", "level": "error", "message": f"번역 오류: {exc}"})

    def _flush_pending_sentence(self, *, translate: bool = True) -> None:
        """Finalize and translate any buffered incomplete sentence."""
        if self._pending_id is None or not self._pending_text:
            self._pending_id = None
            self._pending_text = ""
            self._pending_updated_t = 0.0
            return
        uid = self._pending_id
        full_text = self._pending_text
        self._pending_id = None
        self._pending_text = ""
        self._pending_updated_t = 0.0

        self._emit(
            {
                "type": "subtitle",
                "utterance_id": uid,
                "is_final": True,
                "text": full_text,
                "language": self.language,
                "duration_s": 0.0,
                "latency_ms": 0,
            }
        )
        if translate:
            self._translate_and_emit(uid, full_text, is_final=True)

        self._last_final_text = full_text
        self._last_partial_text.pop(uid, None)
        self._last_partial_tr_time.pop(uid, None)
        self._last_partial_tr_len.pop(uid, None)
        self._last_inference_t = time.monotonic()

    def _maintenance_tick(self, now: float | None = None) -> None:
        """Flush timed-out incomplete sentences, trim MLX cache, and auto-unload on extended idle."""
        t = time.monotonic() if now is None else now

        if (
            self._pending_id is not None
            and self._pending_text
            and self.sentence_flush_timeout_s >= 0
            and (t - self._pending_updated_t) >= self.sentence_flush_timeout_s
        ):
            self._flush_pending_sentence(translate=True)

        if (
            not self._cache_cleared_for_idle
            and self.idle_cache_clear_s >= 0
            and (t - self._last_inference_t) >= self.idle_cache_clear_s
        ):
            mx.clear_cache()
            self._cache_cleared_for_idle = True

        if self.translate_enabled and not self._translator_sleeping and self.translator.is_loaded:
            pause_expired = (
                self._gpu_paused
                and self._paused_since is not None
                and self.pause_unload_s >= 0
                and (t - self._paused_since) >= self.pause_unload_s
            )
            idle_expired = (
                not self._gpu_paused
                and self.idle_unload_s >= 0
                and (t - self._last_inference_t) >= self.idle_unload_s
            )
            if pause_expired or idle_expired:
                self.translator.unload()
                self._translator_sleeping = True
                self._cache_cleared_for_idle = True
                reason = "일시정지" if pause_expired else "무음 대기"
                self._emit(
                    {
                        "type": "status",
                        "level": "info",
                        "message": f"절전 대기 ({reason} — 번역 메모리 해제됨)",
                    }
                )

    def _emit(self, payload: dict[str, Any]) -> None:
        with self._lock:
            emit_event(payload)

    def _enqueue_utterance(self, chunk: UtteranceChunk) -> None:
        # Drop any stale partial items so latency never snowballs on fast speech
        kept: list[UtteranceChunk | _ControlAction | None] = []
        while True:
            try:
                item = self._work_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, UtteranceChunk) and not item.is_final:
                continue
            kept.append(item)
        for item in kept:
            self._work_queue.put(item)
        self._work_queue.put(chunk)

    def _inference_loop(self) -> None:
        try:
            cache_limit_mb = self._apply_mlx_cache_limit()
            loaded_stt = self.stt.load()
            tr_installed = self.translator.is_installed()
            if self.translate_enabled and tr_installed:
                self._emit({"type": "status", "level": "info", "message": "번역 모델 로딩 중..."})
                self.translator.load()

            mx.clear_cache()
            self._last_inference_t = time.monotonic()
            self._cache_cleared_for_idle = True

            self._emit(
                {
                    "type": "ready",
                    "stt_model": loaded_stt,
                    "translate_model": self.translator.model_key,
                    "translate_installed": tr_installed,
                    "translate_enabled": self.translate_enabled,
                    "installed_stt_models": self.stt.installed_keys(),
                    "installed_translate_models": self.translator.installed_keys(),
                    "language": self.language,
                    "target_language": self.target_language,
                    "profile": self.profile,
                    "segmentation_mode": self.segmentation_mode,
                    "cache_limit_mb": cache_limit_mb,
                    "system_ram_gb": self._hw_defaults.ram_gb,
                    "recommended_preset": self._hw_defaults.preset,
                    "models_root": str(self.models_root),
                }
            )
            if not tr_installed:
                self._emit(
                    {
                        "type": "status",
                        "level": "warn",
                        "message": "TranslateGemma 미설치 (원문 모드로 동작 — README 참고 후 다운로드)",
                    }
                )
        except Exception as exc:
            self._emit({"type": "status", "level": "error", "message": f"모델 로드 실패: {exc}"})
            self._stop_event.set()
            return

        while not self._stop_event.is_set():
            try:
                item = self._work_queue.get(timeout=0.2)
            except queue.Empty:
                self._maintenance_tick()
                continue
            if item is None:
                break
            if isinstance(item, _ControlAction):
                self._handle_control_on_gpu(item)
                continue
            self._process_chunk(item)

        self.translator.unload()
        self.stt.unload()

    def _handle_control_on_gpu(self, action: _ControlAction) -> None:
        cmd = action.kind
        data = action.payload
        if cmd == "set_translate":
            want = bool(data.get("enabled", False))
            self._translator_sleeping = False
            if want:
                if not self.translator.is_installed():
                    self.translate_enabled = False
                    self._emit(
                        {
                            "type": "status",
                            "level": "warn",
                            "message": "TranslateGemma 모델이 ~/Models/translate/에 없습니다.",
                        }
                    )
                else:
                    self._emit({"type": "status", "level": "info", "message": f"번역 모델 로딩 중 ({self.translator.model_key})..."})
                    self.translator.load()
                    self.translate_enabled = True
                    self._last_inference_t = time.monotonic()
                    self._emit({"type": "status", "level": "info", "message": f"번역 활성화 ({self.translator.model_key})"})
            else:
                self.translate_enabled = False
                self.translator.unload()
                self._emit({"type": "status", "level": "info", "message": "번역 끔 (메모리 해제됨)"})
            self._emit(
                {
                    "type": "state",
                    "translate_enabled": self.translate_enabled,
                    "translate_installed": self.translator.is_installed(),
                    "translate_model": self.translator.model_key,
                    "installed_stt_models": self.stt.installed_keys(),
                    "installed_translate_models": self.translator.installed_keys(),
                    "stt_model": self.stt.model_key,
                    "language": self.language,
                    "target_language": self.target_language,
                    "profile": self.profile,
                }
            )
        elif cmd == "set_translate_model":
            key = str(data.get("model", DEFAULT_TRANSLATE_KEY)).strip()
            if key not in TRANSLATE_CATALOG:
                self._emit({"type": "status", "level": "error", "message": f"알 수 없는 번역 모델: {key}"})
                return
            if not self.translator.is_installed(key):
                self._emit(
                    {
                        "type": "status",
                        "level": "warn",
                        "message": f"{key} 미설치 — scripts/setup_models.py --with-translate --translate {key} 실행 필요",
                    }
                )
            else:
                self._translator_sleeping = False
                if self.translate_enabled:
                    self._emit({"type": "status", "level": "info", "message": f"번역 모델 전환 중 ({key})..."})
                    self.translator.load(key)
                    mx.clear_cache()
                    self._last_inference_t = time.monotonic()
                    self._emit({"type": "status", "level": "info", "message": f"번역 모델 준비됨 ({key})"})
                else:
                    self.translator.model_key = key
            self._emit(
                {
                    "type": "state",
                    "translate_enabled": self.translate_enabled,
                    "translate_installed": self.translator.is_installed(),
                    "translate_model": self.translator.model_key,
                    "installed_stt_models": self.stt.installed_keys(),
                    "installed_translate_models": self.translator.installed_keys(),
                    "stt_model": self.stt.model_key,
                    "language": self.language,
                    "target_language": self.target_language,
                    "profile": self.profile,
                }
            )
        elif cmd == "set_stt_model":
            key = str(data.get("model", DEFAULT_STT_KEY))
            try:
                self._emit({"type": "status", "level": "info", "message": f"STT 모델 전환 중 ({key})..."})
                loaded = self.stt.load(key)
                mx.clear_cache()
                self._last_inference_t = time.monotonic()
                self._emit({"type": "status", "level": "info", "message": f"STT 모델 준비됨 ({loaded})"})
                self._emit(
                    {
                        "type": "state",
                        "stt_model": loaded,
                        "translate_model": self.translator.model_key,
                        "installed_stt_models": self.stt.installed_keys(),
                        "installed_translate_models": self.translator.installed_keys(),
                        "language": self.language,
                        "profile": self.profile,
                    }
                )
            except Exception as exc:
                self._emit({"type": "status", "level": "error", "message": f"STT 전환 실패: {exc}"})
        elif cmd == "set_profile":
            req = str(data.get("profile", "standard")).strip().lower()
            self.profile = req if req in PROFILE_CACHE_LIMIT_MB else "standard"
            limit_mb = self._apply_mlx_cache_limit()
            mx.clear_cache()
            self._cache_cleared_for_idle = True
            self._emit(
                {
                    "type": "state",
                    "profile": self.profile,
                    "cache_limit_mb": limit_mb,
                    "stt_model": self.stt.model_key,
                    "language": self.language,
                }
            )
        elif cmd == "set_paused":
            paused = bool(data.get("paused", False))
            self._gpu_paused = paused
            if paused:
                self._flush_pending_sentence(translate=True)
                self._paused_since = time.monotonic()
                mx.clear_cache()
                self._cache_cleared_for_idle = True
            else:
                self._paused_since = None
                self._last_inference_t = time.monotonic()
                if self._translator_sleeping and self.translate_enabled and self.translator.is_installed():
                    self._emit({"type": "status", "level": "info", "message": "번역 모델 재로딩 중..."})
                    self.translator.load()
                    self._translator_sleeping = False
                    self._last_inference_t = time.monotonic()
                    self._emit({"type": "status", "level": "info", "message": "번역 준비 완료"})
        elif cmd == "set_segmentation_mode":
            req = str(data.get("mode", "sentence")).strip().lower()
            self.segmentation_mode = req if req in ("sentence", "fast") else "sentence"
            if self.segmentation_mode == "fast":
                self._flush_pending_sentence(translate=True)
            self._emit(
                {
                    "type": "state",
                    "segmentation_mode": self.segmentation_mode,
                    "language": self.language,
                    "target_language": self.target_language,
                    "profile": self.profile,
                }
            )
        elif cmd == "set_language":
            self._flush_pending_sentence(translate=True)
            self.language = str(data.get("language", "ja")).strip().lower()
            self._emit(
                {
                    "type": "state",
                    "language": self.language,
                    "target_language": self.target_language,
                }
            )
        elif cmd == "set_target_language":
            self._flush_pending_sentence(translate=True)
            self.target_language = str(data.get("target_language", "ko")).strip().lower()
            self._emit(
                {
                    "type": "state",
                    "language": self.language,
                    "target_language": self.target_language,
                }
            )
        elif cmd == "clear_pending":
            self._pending_id = None
            self._pending_text = ""
            self._pending_updated_t = 0.0
            self._last_final_text = ""
            self._last_partial_text.clear()

    def _process_chunk(self, chunk: UtteranceChunk) -> None:
        self._last_inference_t = time.monotonic()
        self._cache_cleared_for_idle = False
        try:
            text, stt_ms = self.stt.transcribe(chunk.audio, language=self.language)
        except Exception as exc:
            self._emit({"type": "status", "level": "error", "message": f"STT 오류: {exc}"})
            return

        if not text:
            self._last_inference_t = time.monotonic()
            return

        dedup_ref = self._pending_text if self._pending_text else self._last_final_text
        if chunk.from_forced_split and dedup_ref:
            text = dedup_overlap_prefix(dedup_ref, text)

        if self.segmentation_mode == "sentence" and self._pending_id is not None:
            display_id = self._pending_id
            combined_text = join_sentence_parts(self._pending_text, text)
        else:
            display_id = chunk.utterance_id
            combined_text = text

        if not chunk.is_final:
            if self._last_partial_text.get(display_id) == combined_text:
                return
            self._last_partial_text[display_id] = combined_text
            self._emit(
                {
                    "type": "subtitle",
                    "utterance_id": display_id,
                    "is_final": False,
                    "text": combined_text,
                    "language": self.language,
                    "duration_s": chunk.duration_s,
                    "latency_ms": stt_ms,
                }
            )
            if self.translate_partials and self._work_queue.empty():
                now = time.monotonic()
                prev_t = self._last_partial_tr_time.get(display_id, 0.0)
                prev_len = self._last_partial_tr_len.get(display_id, 0)
                if chunk.duration_s >= 1.3 and (now - prev_t) >= 1.1 and (len(combined_text) - prev_len) >= 5:
                    self._translate_and_emit(display_id, combined_text, is_final=False)
            self._last_inference_t = time.monotonic()
            return

        # VAD chunk finalized: in 'sentence' mode, hold incomplete clauses briefly so breaths don't break translation
        if self.segmentation_mode == "sentence":
            complete = is_sentence_complete(combined_text) or _exceeds_sentence_limit(combined_text)
            if not complete:
                self._pending_id = display_id
                self._pending_text = combined_text
                self._pending_updated_t = time.monotonic()
                self._last_partial_text[display_id] = combined_text
                self._emit(
                    {
                        "type": "subtitle",
                        "utterance_id": display_id,
                        "is_final": False,
                        "text": combined_text,
                        "language": self.language,
                        "duration_s": chunk.duration_s,
                        "latency_ms": stt_ms,
                    }
                )
                self._last_inference_t = time.monotonic()
                return
            self._pending_id = None
            self._pending_text = ""
            self._pending_updated_t = 0.0

        self._emit(
            {
                "type": "subtitle",
                "utterance_id": display_id,
                "is_final": True,
                "text": combined_text,
                "language": self.language,
                "duration_s": chunk.duration_s,
                "latency_ms": stt_ms,
            }
        )
        self._translate_and_emit(display_id, combined_text, is_final=True)

        self._last_final_text = combined_text
        self._last_partial_text.pop(display_id, None)
        self._last_partial_tr_time.pop(display_id, None)
        self._last_partial_tr_len.pop(display_id, None)
        self._last_inference_t = time.monotonic()

    def run_stdio(self) -> None:
        vad_runner = SileroProbRunner(models_root=self.models_root)
        vad_buf = StreamingVADBuffer(vad_runner, reset_fn=vad_runner.reset)
        vad_buf.set_profile(self.profile)
        vad_buf.set_segmentation_mode(self.segmentation_mode)

        gpu_thread = threading.Thread(target=self._inference_loop, name="mlx-inference", daemon=True)
        gpu_thread.start()

        stdin = sys.stdin.buffer
        last_speaking = False
        try:
            while not self._stop_event.is_set():
                frame = read_frame(stdin)
                if frame is None:
                    break
                msg_type, payload = frame
                if msg_type == MSG_PCM:
                    if self.paused:
                        continue
                    pcm = decode_pcm(payload)
                    chunks = vad_buf.push(pcm)
                    speaking = vad_buf.in_speech
                    if speaking != last_speaking:
                        last_speaking = speaking
                        self._emit({"type": "activity", "speaking": speaking})
                    for ch in chunks:
                        self._enqueue_utterance(ch)
                elif msg_type == MSG_CTRL:
                    ctrl = decode_ctrl(payload)
                    cmd = str(ctrl.get("cmd", "")).strip()
                    if cmd == "quit":
                        break
                    elif cmd == "pause":
                        self.paused = bool(ctrl.get("paused", False))
                        if self.paused:
                            flushed = vad_buf.flush()
                            if flushed is not None:
                                self._enqueue_utterance(flushed)
                            if last_speaking:
                                last_speaking = False
                                self._emit({"type": "activity", "speaking": False})
                        self._work_queue.put(_ControlAction(kind="set_paused", payload={"paused": self.paused}))
                    elif cmd == "clear":
                        vad_buf.reset()
                        self._work_queue.put(_ControlAction(kind="clear_pending", payload={}))
                    elif cmd == "set_language":
                        self._work_queue.put(_ControlAction(kind="set_language", payload=ctrl))
                    elif cmd == "set_target_language":
                        self._work_queue.put(_ControlAction(kind="set_target_language", payload=ctrl))
                    elif cmd == "set_profile":
                        req_profile = vad_buf.set_profile(str(ctrl.get("profile", "standard")))
                        self._work_queue.put(_ControlAction(kind="set_profile", payload={"profile": req_profile}))
                    elif cmd == "set_segmentation_mode":
                        req_mode = vad_buf.set_segmentation_mode(str(ctrl.get("mode", "sentence")))
                        self._work_queue.put(_ControlAction(kind="set_segmentation_mode", payload={"mode": req_mode}))
                    elif cmd in ("set_translate", "set_translate_model", "set_stt_model"):
                        self._work_queue.put(_ControlAction(kind=cmd, payload=ctrl))
        finally:
            flushed = vad_buf.flush()
            if flushed is not None:
                self._enqueue_utterance(flushed)
            self._work_queue.put(None)
            gpu_thread.join(timeout=5.0)


def decode_audio_ffmpeg(path: Path, duration_s: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if duration_s is not None and duration_s > 0:
        cmd += ["-t", str(duration_s)]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def run_benchmark(
    audio_path: Path,
    *,
    duration_s: float = 20.0,
    language: str = "ja",
    stt_model: str = DEFAULT_STT_KEY,
    translate_model: str = DEFAULT_TRANSLATE_KEY,
    translate: bool = False,
    profile: str = "standard",
) -> None:
    """Simulate real-time 64ms audio feeding on a local file and report latencies."""
    models_root = get_models_root()
    raw_profile = profile.strip().lower()
    if raw_profile == "auto":
        norm_profile = recommend_hardware_defaults().profile
    elif raw_profile in PROFILE_CACHE_LIMIT_MB:
        norm_profile = raw_profile
    else:
        norm_profile = "standard"
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(PROFILE_CACHE_LIMIT_MB[norm_profile] * 1024 * 1024)
    samples = decode_audio_ffmpeg(audio_path, duration_s=duration_s)
    print(f"Benchmark audio: {audio_path.name} ({samples.size / SAMPLE_RATE:.2f}s @ 16kHz, profile={norm_profile})")

    vad_runner = SileroProbRunner(models_root=models_root)
    vad_buf = StreamingVADBuffer(vad_runner, reset_fn=vad_runner.reset)
    vad_buf.set_profile(norm_profile)
    stt = STTEngine(model_key=stt_model, models_root=models_root)
    t_load0 = time.perf_counter()
    loaded_stt = stt.load()
    print(f"Loaded STT '{loaded_stt}' in {(time.perf_counter() - t_load0) * 1000:.0f} ms")

    translator = LocalTranslator(model_key=translate_model, models_root=models_root)
    tr_active = False
    if translate and translator.is_installed():
        t_tr0 = time.perf_counter()
        translator.load()
        tr_active = True
        print(f"Loaded translator '{translator.model_key}' in {(time.perf_counter() - t_tr0) * 1000:.0f} ms")
    elif translate:
        print(f"Translator '{translate_model}' not installed yet — benchmarking STT only.")

    step = 1024  # 64ms chunks
    stt_latencies: list[int] = []
    tr_latencies: list[int] = []
    finals = 0
    partials = 0
    last_final_text = ""

    for pos in range(0, samples.size, step):
        for ch in vad_buf.push(samples[pos : pos + step]):
            text, stt_ms = stt.transcribe(ch.audio, language=language)
            if not text:
                continue
            if ch.from_forced_split and last_final_text:
                text = dedup_overlap_prefix(last_final_text, text)
            stt_latencies.append(stt_ms)
            tag = "FINAL  " if ch.is_final else "PARTIAL"
            if ch.is_final:
                finals += 1
                last_final_text = text
            else:
                partials += 1
            tr_note = ""
            if ch.is_final and tr_active:
                tr_text, tr_ms = translator.translate(text, source_lang=language, target_lang="ko")
                tr_latencies.append(tr_ms)
                tr_note = f"\n        -> [KO {tr_ms}ms] {tr_text}"
            print(f"[{tag} #{ch.utterance_id:02d} dur={ch.duration_s:4.2f}s stt={stt_ms:3d}ms] {text}{tr_note}")

    flushed = vad_buf.flush()
    if flushed is not None:
        text, stt_ms = stt.transcribe(flushed.audio, language=language)
        if text:
            if flushed.from_forced_split and last_final_text:
                text = dedup_overlap_prefix(last_final_text, text)
            stt_latencies.append(stt_ms)
            finals += 1
            tr_note = ""
            if tr_active:
                tr_text, tr_ms = translator.translate(text, source_lang=language, target_lang="ko")
                tr_latencies.append(tr_ms)
                tr_note = f"\n        -> [KO {tr_ms}ms] {tr_text}"
            print(f"[FINAL   #{flushed.utterance_id:02d} dur={flushed.duration_s:4.2f}s stt={stt_ms:3d}ms] {text}{tr_note}")

    audio_ms = (samples.size / SAMPLE_RATE) * 1000.0
    stt_total_ms = sum(stt_latencies)
    tr_total_ms = sum(tr_latencies)
    if stt_latencies:
        avg_stt = stt_total_ms / len(stt_latencies)
        print(
            f"\nSummary: {finals} finals, {partials} partials ({len(stt_latencies)} STT calls) | "
            f"STT avg={avg_stt:.0f}ms, max={max(stt_latencies)}ms, total={stt_total_ms}ms"
        )
    if tr_latencies:
        print(
            f"Translate ({len(tr_latencies)} calls): "
            f"avg={tr_total_ms / len(tr_latencies):.0f}ms, max={max(tr_latencies)}ms, total={tr_total_ms}ms"
        )
    if audio_ms > 0:
        duty_pct = ((stt_total_ms + tr_total_ms) / audio_ms) * 100.0
        print(f"Estimated MLX GPU duty cycle: {duty_pct:.1f}% ({stt_total_ms + tr_total_ms}ms / {audio_ms:.0f}ms)")


def main() -> None:
    parser = argparse.ArgumentParser(description="GhostSub MLX streaming worker")
    parser.add_argument("--stt-model", default=DEFAULT_STT_KEY)
    parser.add_argument("--translate-model", default=DEFAULT_TRANSLATE_KEY)
    parser.add_argument("--language", default="ja")
    parser.add_argument("--target-language", default="ko")
    parser.add_argument("--no-translate", action="store_true")
    parser.add_argument("--translate-partials", action="store_true")
    parser.add_argument("--profile", choices=("auto", "standard", "eco"), default="auto")
    parser.add_argument("--segmentation-mode", choices=("sentence", "fast"), default="sentence")
    parser.add_argument("--benchmark-audio", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=20.0)
    args = parser.parse_args()

    if args.benchmark_audio is not None:
        run_benchmark(
            args.benchmark_audio.expanduser().resolve(),
            duration_s=args.duration,
            language=args.language,
            stt_model=args.stt_model,
            translate_model=args.translate_model,
            translate=not args.no_translate,
            profile=args.profile,
        )
        return

    worker = LiveWorker(
        stt_model=args.stt_model,
        translate_model=args.translate_model,
        language=args.language,
        target_language=args.target_language,
        translate_enabled=not args.no_translate,
        translate_partials=args.translate_partials,
        profile=args.profile,
        segmentation_mode=args.segmentation_mode,
    )
    worker.run_stdio()


if __name__ == "__main__":
    main()
