#!/usr/bin/env python3
"""GhostSub MLX streaming worker: stdin PCM/CTRL -> stdout JSONL subtitles."""

from __future__ import annotations

import argparse
import os
import queue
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

import numpy as np

from .config import DEFAULT_STT_KEY, DEFAULT_TRANSLATE_KEY, SAMPLE_RATE, get_models_root
from .protocol import MSG_CTRL, MSG_PCM, decode_ctrl, decode_pcm, emit_event, read_frame
from .stt_engine import STTEngine
from .translator import LocalTranslator
from .vad_stream import SileroProbRunner, StreamingVADBuffer, UtteranceChunk


_EDGE_PUNCT = " \t\n\r。、.,!?！？「」『』()（）・…"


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
        models_root: Path | None = None,
    ) -> None:
        self.models_root = models_root if models_root is not None else get_models_root()
        self.language = language
        self.target_language = target_language
        self.paused = False

        self.stt = STTEngine(model_key=stt_model, models_root=self.models_root)
        self.translator = LocalTranslator(model_key=translate_model, models_root=self.models_root)
        self.translate_enabled = bool(translate_enabled and self.translator.is_installed())
        self.translate_partials = bool(translate_partials)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._work_queue: queue.Queue[UtteranceChunk | _ControlAction | None] = queue.Queue()

        self._last_partial_text: dict[int, str] = {}
        self._last_partial_tr_time: dict[int, float] = {}
        self._last_partial_tr_len: dict[int, int] = {}
        self._last_final_text: str = ""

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
            loaded_stt = self.stt.load()
            tr_installed = self.translator.is_installed()
            if self.translate_enabled and tr_installed:
                self._emit({"type": "status", "level": "info", "message": "번역 모델 로딩 중..."})
                self.translator.load()

            self._emit(
                {
                    "type": "ready",
                    "stt_model": loaded_stt,
                    "translate_model": self.translator.model_key,
                    "translate_installed": tr_installed,
                    "translate_enabled": self.translate_enabled,
                    "language": self.language,
                    "target_language": self.target_language,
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
                    self._emit({"type": "status", "level": "info", "message": "번역 모델 로딩 중..."})
                    self.translator.load()
                    self.translate_enabled = True
                    self._emit({"type": "status", "level": "info", "message": "번역 활성화 (TranslateGemma 4B)"})
            else:
                self.translate_enabled = False
                self.translator.unload()
                self._emit({"type": "status", "level": "info", "message": "번역 끔 (메모리 해제됨)"})
            self._emit(
                {
                    "type": "state",
                    "translate_enabled": self.translate_enabled,
                    "translate_installed": self.translator.is_installed(),
                    "stt_model": self.stt.model_key,
                    "language": self.language,
                    "target_language": self.target_language,
                }
            )
        elif cmd == "set_stt_model":
            key = str(data.get("model", DEFAULT_STT_KEY))
            try:
                self._emit({"type": "status", "level": "info", "message": f"STT 모델 전환 중 ({key})..."})
                loaded = self.stt.load(key)
                self._emit({"type": "status", "level": "info", "message": f"STT 모델 준비됨 ({loaded})"})
                self._emit({"type": "state", "stt_model": loaded, "language": self.language})
            except Exception as exc:
                self._emit({"type": "status", "level": "error", "message": f"STT 전환 실패: {exc}"})

    def _process_chunk(self, chunk: UtteranceChunk) -> None:
        try:
            text, stt_ms = self.stt.transcribe(chunk.audio, language=self.language)
        except Exception as exc:
            self._emit({"type": "status", "level": "error", "message": f"STT 오류: {exc}"})
            return

        if not text:
            return

        if chunk.from_forced_split and self._last_final_text:
            text = dedup_overlap_prefix(self._last_final_text, text)

        if not chunk.is_final and self._last_partial_text.get(chunk.utterance_id) == text:
            return
        self._last_partial_text[chunk.utterance_id] = text

        self._emit(
            {
                "type": "subtitle",
                "utterance_id": chunk.utterance_id,
                "is_final": chunk.is_final,
                "text": text,
                "language": self.language,
                "duration_s": chunk.duration_s,
                "latency_ms": stt_ms,
            }
        )

        # Decide whether to translate now (final-only by default to cut fanless GPU load)
        should_translate = False
        now = time.monotonic()
        if self.translate_enabled and self.translator.is_installed():
            if chunk.is_final:
                should_translate = True
            elif self.translate_partials and self._work_queue.empty():
                prev_t = self._last_partial_tr_time.get(chunk.utterance_id, 0.0)
                prev_len = self._last_partial_tr_len.get(chunk.utterance_id, 0)
                if chunk.duration_s >= 1.3 and (now - prev_t) >= 1.1 and (len(text) - prev_len) >= 5:
                    should_translate = True

        if should_translate:
            try:
                abort_fn = None if chunk.is_final else (lambda: not self._work_queue.empty())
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
                            "utterance_id": chunk.utterance_id,
                            "is_final": bool(chunk.is_final and is_done),
                            "translation": partial_tr,
                            "target_language": self.target_language,
                            "latency_ms": tr_ms,
                        }
                    )
                if last_tr:
                    self._last_partial_tr_time[chunk.utterance_id] = time.monotonic()
                    self._last_partial_tr_len[chunk.utterance_id] = len(text)
            except Exception as exc:
                self._emit({"type": "status", "level": "error", "message": f"번역 오류: {exc}"})

        if chunk.is_final:
            self._last_final_text = text
            self._last_partial_text.pop(chunk.utterance_id, None)
            self._last_partial_tr_time.pop(chunk.utterance_id, None)
            self._last_partial_tr_len.pop(chunk.utterance_id, None)

    def run_stdio(self) -> None:
        vad_runner = SileroProbRunner(models_root=self.models_root)
        vad_buf = StreamingVADBuffer(vad_runner, reset_fn=vad_runner.reset)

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
                    elif cmd == "clear":
                        vad_buf.reset()
                    elif cmd == "set_language":
                        self.language = str(ctrl.get("language", "ja")).strip().lower()
                        self._emit({"type": "state", "language": self.language})
                    elif cmd == "set_target_language":
                        self.target_language = str(ctrl.get("target_language", "ko")).strip().lower()
                        self._emit({"type": "state", "target_language": self.target_language})
                    elif cmd in ("set_translate", "set_stt_model"):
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
    translate: bool = False,
) -> None:
    """Simulate real-time 64ms audio feeding on a local file and report latencies."""
    models_root = get_models_root()
    samples = decode_audio_ffmpeg(audio_path, duration_s=duration_s)
    print(f"Benchmark audio: {audio_path.name} ({samples.size / SAMPLE_RATE:.2f}s @ 16kHz)")

    vad_runner = SileroProbRunner(models_root=models_root)
    vad_buf = StreamingVADBuffer(vad_runner, reset_fn=vad_runner.reset)
    stt = STTEngine(model_key=stt_model, models_root=models_root)
    t_load0 = time.perf_counter()
    loaded_stt = stt.load()
    print(f"Loaded STT '{loaded_stt}' in {(time.perf_counter() - t_load0) * 1000:.0f} ms")

    translator = LocalTranslator(models_root=models_root)
    tr_active = False
    if translate and translator.is_installed():
        t_tr0 = time.perf_counter()
        translator.load()
        tr_active = True
        print(f"Loaded translator in {(time.perf_counter() - t_tr0) * 1000:.0f} ms")
    elif translate:
        print("TranslateGemma not installed yet — benchmarking STT only.")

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
    parser.add_argument("--benchmark-audio", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=20.0)
    args = parser.parse_args()

    if args.benchmark_audio is not None:
        run_benchmark(
            args.benchmark_audio.expanduser().resolve(),
            duration_s=args.duration,
            language=args.language,
            stt_model=args.stt_model,
            translate=not args.no_translate,
        )
        return

    worker = LiveWorker(
        stt_model=args.stt_model,
        translate_model=args.translate_model,
        language=args.language,
        target_language=args.target_language,
        translate_enabled=not args.no_translate,
        translate_partials=args.translate_partials,
    )
    worker.run_stdio()


if __name__ == "__main__":
    main()
