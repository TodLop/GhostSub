"""Unit tests for GhostSub protocol, streaming VAD, translator template, and ~/Models hub."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np

from engine.config import (
    SAMPLE_RATE,
    STT_CATALOG,
    TRANSLATE_CATALOG,
    VAD_SPEC,
    get_models_root,
    recommend_hardware_defaults,
)
from engine.protocol import MSG_CTRL, MSG_PCM, decode_ctrl, decode_pcm, encode_ctrl, encode_pcm, read_frame
from engine.stt_engine import STTEngine
from engine.translator import (
    build_hymt_messages,
    build_messages_for_style,
    build_qwen3_messages,
    build_translategemma_messages,
    clean_translation_output,
    compute_max_tokens,
    detect_source_language,
)
from engine.vad_stream import FRAME_SAMPLES, StreamingVADBuffer, UtteranceChunk
from engine.worker import (
    LiveWorker,
    _ControlAction,
    dedup_overlap_prefix,
    is_sentence_complete,
    join_sentence_parts,
)


class TestProtocol(unittest.TestCase):
    def test_pcm_and_ctrl_framing_roundtrip(self) -> None:
        pcm_in = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
        ctrl_in = {"cmd": "set_language", "language": "ja", "note": "한글"}

        stream = io.BytesIO(encode_pcm(pcm_in) + encode_ctrl(ctrl_in))

        t1, p1 = read_frame(stream)
        self.assertEqual(t1, MSG_PCM)
        np.testing.assert_allclose(decode_pcm(p1), pcm_in, atol=1e-6)

        t2, p2 = read_frame(stream)
        self.assertEqual(t2, MSG_CTRL)
        self.assertEqual(decode_ctrl(p2), ctrl_in)

        self.assertIsNone(read_frame(stream))


class TestStreamingVADBuffer(unittest.TestCase):
    def test_preroll_partial_and_final_on_silence(self) -> None:
        # Energy-based mock prob: loud frame -> 0.9, quiet frame -> 0.05
        def mock_prob(frame: np.ndarray) -> float:
            return 0.9 if float(np.max(np.abs(frame))) > 0.1 else 0.05

        buf = StreamingVADBuffer(
            mock_prob,
            pre_roll_s=0.16,
            min_speech_s=0.20,
            end_silence_s=0.32,
            min_partial_s=0.50,
            partial_interval_s=0.50,
            max_utterance_s=5.0,
        )

        silence = np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
        speech = np.full(int(1.2 * SAMPLE_RATE), 0.3, dtype=np.float32)

        self.assertEqual(buf.push(silence), [])
        self.assertFalse(buf.in_speech)

        emitted_speech = buf.push(speech)
        self.assertTrue(buf.in_speech)
        self.assertTrue(any(not c.is_final for c in emitted_speech))

        emitted_end = buf.push(silence)
        self.assertFalse(buf.in_speech)
        finals = [c for c in emitted_end if c.is_final]
        self.assertEqual(len(finals), 1)
        # Should include pre-roll + speech (> 1.2s)
        self.assertGreater(finals[0].duration_s, 1.2)

    def test_forced_split_on_long_continuous_speech(self) -> None:
        buf = StreamingVADBuffer(
            lambda frame: 0.95,
            min_speech_s=0.20,
            end_silence_s=0.32,
            min_partial_s=10.0,
            partial_interval_s=10.0,
            max_utterance_s=2.0,
            overlap_tail_s=0.2,
        )
        # 2.5 seconds of continuous speech with a quiet dip around 1.6s
        audio = np.full(int(2.5 * SAMPLE_RATE), 0.4, dtype=np.float32)
        audio[int(1.55 * SAMPLE_RATE) : int(1.65 * SAMPLE_RATE)] = 0.01

        chunks = buf.push(audio)
        finals = [c for c in chunks if c.is_final]
        self.assertEqual(len(finals), 1)
        self.assertFalse(finals[0].from_forced_split)
        self.assertLess(finals[0].duration_s, 2.0)
        self.assertTrue(buf.in_speech)

        flushed = buf.flush()
        self.assertIsNotNone(flushed)
        self.assertTrue(flushed.from_forced_split)
        self.assertEqual(flushed.utterance_id, finals[0].utterance_id + 1)

    def test_dynamic_partial_interval_slows_after_threshold(self) -> None:
        buf = StreamingVADBuffer(
            lambda frame: 0.95,
            min_partial_s=0.50,
            partial_interval_s=0.45,
            long_partial_threshold_s=1.50,
            long_partial_interval_s=0.90,
            max_utterance_s=5.0,
        )
        # 3.4s continuous speech: early phase (~0.5..1.5s) emits every 0.45s,
        # later phase (~1.5..3.4s) slows to 0.90s -> fewer total partials than fixed 0.45s
        chunks = buf.push(np.full(int(3.4 * SAMPLE_RATE), 0.3, dtype=np.float32))
        partials = [c for c in chunks if not c.is_final]
        self.assertGreaterEqual(len(partials), 3)
        self.assertLessEqual(len(partials), 5)

    def test_eco_profile_reduces_partials_while_keeping_finals(self) -> None:
        speech = np.full(int(2.6 * SAMPLE_RATE), 0.3, dtype=np.float32)
        silence = np.zeros(int(0.8 * SAMPLE_RATE), dtype=np.float32)

        def run_with_profile(profile: str) -> tuple[int, int]:
            buf = StreamingVADBuffer(
                lambda frame: 0.9 if float(np.max(np.abs(frame))) > 0.1 else 0.05,
                max_utterance_s=5.0,
            )
            self.assertEqual(buf.set_profile(profile), profile)
            chunks = buf.push(speech) + buf.push(silence)
            partials = sum(1 for c in chunks if not c.is_final)
            finals = sum(1 for c in chunks if c.is_final)
            return partials, finals

        std_partials, std_finals = run_with_profile("standard")
        eco_partials, eco_finals = run_with_profile("eco")
        self.assertEqual(std_finals, 1)
        self.assertEqual(eco_finals, 1)
        self.assertLess(eco_partials, std_partials)

    def test_arbitrary_chunk_sizes(self) -> None:
        buf = StreamingVADBuffer(lambda frame: 0.9 if frame[0] > 0.1 else 0.0)
        # Push odd sizes (not multiples of FRAME_SAMPLES=512)
        out = []
        for _ in range(30):
            out.extend(buf.push(np.full(333, 0.25, dtype=np.float32)))
        for _ in range(60):
            out.extend(buf.push(np.zeros(333, dtype=np.float32)))
        self.assertTrue(any(c.is_final for c in out))
        self.assertEqual(FRAME_SAMPLES, 512)

    def test_segmentation_mode_switching(self) -> None:
        buf = StreamingVADBuffer(lambda frame: 0.0)
        self.assertEqual(buf.set_segmentation_mode("sentence"), "sentence")
        sent_sil = buf.end_silence_frames
        sent_max = buf.max_utterance_frames

        self.assertEqual(buf.set_segmentation_mode("fast"), "fast")
        self.assertLess(buf.end_silence_frames, sent_sil)
        self.assertLess(buf.max_utterance_frames, sent_max)


class TestTranslatorFormatting(unittest.TestCase):
    def test_translategemma_messages_and_cleanup(self) -> None:
        msgs = build_translategemma_messages("おはようございます", source_lang="ja", target_lang="ko")
        self.assertEqual(msgs[0]["role"], "user")
        content = msgs[0]["content"][0]
        self.assertEqual(content["source_lang_code"], "ja")
        self.assertEqual(content["target_lang_code"], "ko")
        self.assertEqual(content["text"], "おはようございます")

        auto_msgs = build_translategemma_messages("テスト", source_lang="auto", target_lang="ko")
        self.assertEqual(auto_msgs[0]["content"][0]["source_lang_code"], "ja")

        self.assertEqual(clean_translation_output("안녕하세요\n<end_of_turn> "), "안녕하세요")
        self.assertEqual(
            clean_translation_output("<think>internal reasoning</think>\n안녕하세요<|im_end|>"),
            "안녕하세요",
        )
        self.assertEqual(
            clean_translation_output("안녕하세요<think>unclosed tail"),
            "안녕하세요",
        )

    def test_hymt_and_qwen3_prompt_builders(self) -> None:
        hymt_ja_ko = build_hymt_messages("おはようございます", source_lang="ja", target_lang="ko")
        self.assertIn("Translate the following segment into Korean", hymt_ja_ko[0]["content"])
        self.assertIn("おはようございます", hymt_ja_ko[0]["content"])

        hymt_zh_ko = build_hymt_messages("你好世界", source_lang="zh", target_lang="ko")
        self.assertIn("将以下文本翻译为韩语", hymt_zh_ko[0]["content"])
        self.assertIn("你好世界", hymt_zh_ko[0]["content"])

        qwen_en_ko = build_qwen3_messages("Hello world", source_lang="en", target_lang="ko")
        self.assertIn("English", qwen_en_ko[0]["content"])
        self.assertIn("Korean", qwen_en_ko[0]["content"])
        self.assertIn("Hello world", qwen_en_ko[0]["content"])

        dispatched = build_messages_for_style("hy-mt", "Test", source_lang="en", target_lang="ko")
        self.assertEqual(dispatched, build_hymt_messages("Test", source_lang="en", target_lang="ko"))
        self.assertIn("cohere-nano-8bit", STT_CATALOG)
        self.assertIn("hy-mt-1.8b", TRANSLATE_CATALOG)
        self.assertIn("qwen3-1.7b", TRANSLATE_CATALOG)

        self.assertEqual(detect_source_language("Hello world, how are you?"), "en")
        self.assertEqual(detect_source_language("今日はいい天気です。"), "ja")
        self.assertEqual(detect_source_language("안녕하세요 반갑습니다"), "ko")
        self.assertEqual(detect_source_language("今天天气很好"), "zh")

    def test_compute_max_tokens_and_overlap_dedup(self) -> None:
        self.assertEqual(compute_max_tokens("はい。"), 24)
        self.assertGreater(compute_max_tokens("番組は文化放送ショッピングウェブサイトまで。"), 50)
        self.assertGreater(compute_max_tokens("This is a long complete sentence with many clauses " * 3), 96)
        self.assertLessEqual(compute_max_tokens("あ" * 150), 256)
        self.assertLess(compute_max_tokens("Hello world how are you"), 60)

        self.assertEqual(
            dedup_overlap_prefix("今話題の漫画990。", "990金号室を大特集!"),
            "金号室を大特集!",
        )
        self.assertEqual(
            dedup_overlap_prefix("漫画家の南賀先生", "先生をお迎えします"),
            "をお迎えします",
        )
        self.assertEqual(
            dedup_overlap_prefix("まったく別の文。", "新しい話題です。"),
            "新しい話題です。",
        )
        # Full identical text should not collapse to empty string
        self.assertEqual(dedup_overlap_prefix("はい。", "はい。"), "はい。")


class TestSharedModelsHub(unittest.TestCase):
    def test_models_hub_symlink_and_env_resolution(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "Models"
            stt_real = hub / "stt" / "cohere-transcribe-2.0-nano-bf16"
            vad_real = hub / "audio" / "silero-vad"
            stt_real.mkdir(parents=True)
            vad_real.mkdir(parents=True)
            (stt_real / "config.json").write_text("{}", encoding="utf-8")
            (vad_real / "config.json").write_text("{}", encoding="utf-8")

            # Verify symlinked project model directories resolve cleanly into central hub
            project_link = Path(tmp) / "project_models" / "cohere-transcribe-2.0-nano-bf16"
            project_link.parent.mkdir(parents=True)
            project_link.symlink_to(stt_real)
            self.assertTrue(project_link.is_symlink())
            self.assertEqual(project_link.resolve(), stt_real.resolve())

            prev = os.environ.get("AI_MODELS_DIR")
            try:
                os.environ["AI_MODELS_DIR"] = str(hub)
                root = get_models_root()
                self.assertEqual(root, hub.resolve())
                self.assertTrue(VAD_SPEC.is_ready(root))
                self.assertTrue(STT_CATALOG["cohere-nano"].is_ready(root))

                # Requesting cohere-nano-8bit when only cohere-nano is installed falls back cleanly
                stt = STTEngine(model_key="cohere-nano-8bit", models_root=root)
                resolved_path = stt.resolve_path("cohere-nano-8bit")
                self.assertEqual(stt.model_key, "cohere-nano")
                self.assertEqual(resolved_path, stt_real.resolve())
            finally:
                if prev is None:
                    os.environ.pop("AI_MODELS_DIR", None)
                else:
                    os.environ["AI_MODELS_DIR"] = prev


class TestWorkerResourceManagement(unittest.TestCase):
    def test_cache_limit_resolution_and_env_override(self) -> None:
        import os

        prev = os.environ.get("GHOSTSUB_MLX_CACHE_MB")
        try:
            os.environ.pop("GHOSTSUB_MLX_CACHE_MB", None)
            w_std = LiveWorker(profile="standard", translate_enabled=False)
            w_eco = LiveWorker(profile="eco", translate_enabled=False)
            self.assertEqual(w_std._resolve_cache_limit_mb(), 256)
            self.assertEqual(w_eco._resolve_cache_limit_mb(), 128)

            os.environ["GHOSTSUB_MLX_CACHE_MB"] = "192"
            self.assertEqual(w_std._resolve_cache_limit_mb(), 192)
        finally:
            if prev is None:
                os.environ.pop("GHOSTSUB_MLX_CACHE_MB", None)
            else:
                os.environ["GHOSTSUB_MLX_CACHE_MB"] = prev

    def test_pause_and_idle_auto_unload_and_resume_wakeup(self) -> None:
        class FakeTranslator:
            def __init__(self) -> None:
                self.loaded = True
                self.load_calls = 0
                self.unload_calls = 0

            def is_installed(self) -> bool:
                return True

            @property
            def is_loaded(self) -> bool:
                return self.loaded

            def load(self) -> bool:
                self.loaded = True
                self.load_calls += 1
                return True

            def unload(self) -> None:
                self.loaded = False
                self.unload_calls += 1

        worker = LiveWorker(
            translate_enabled=False,
            idle_cache_clear_s=5.0,
            pause_unload_s=30.0,
            idle_unload_s=180.0,
        )
        fake_tr = FakeTranslator()
        worker.translator = fake_tr  # type: ignore[assignment]
        worker.translate_enabled = True
        emitted: list[dict] = []
        worker._emit = emitted.append  # type: ignore[method-assign]

        # 1) Active inference sets cache dirty; after 5s silence, cache clears without unloading translator
        worker._last_inference_t = 100.0
        worker._cache_cleared_for_idle = False
        worker._maintenance_tick(now=106.0)
        self.assertTrue(worker._cache_cleared_for_idle)
        self.assertTrue(fake_tr.is_loaded)
        self.assertFalse(worker._translator_sleeping)

        # 2) Extended silence (>= 180s) auto-unloads translator
        worker._maintenance_tick(now=281.0)
        self.assertFalse(fake_tr.is_loaded)
        self.assertTrue(worker._translator_sleeping)
        self.assertEqual(fake_tr.unload_calls, 1)

        # 3) Pause -> after grace (>= 30s) auto-unloads; unpause immediately wakes translator
        fake_tr.loaded = True
        worker._translator_sleeping = False
        worker._handle_control_on_gpu(_ControlAction("set_paused", {"paused": True}))
        pause_t = worker._paused_since
        assert pause_t is not None
        worker._maintenance_tick(now=pause_t + 10.0)
        self.assertTrue(fake_tr.is_loaded)  # still within 30s grace
        worker._maintenance_tick(now=pause_t + 31.0)
        self.assertFalse(fake_tr.is_loaded)
        self.assertTrue(worker._translator_sleeping)

        worker._handle_control_on_gpu(_ControlAction("set_paused", {"paused": False}))
        self.assertTrue(fake_tr.is_loaded)
        self.assertFalse(worker._translator_sleeping)
        self.assertEqual(fake_tr.load_calls, 1)

    def test_set_translate_model_switches_and_handles_missing(self) -> None:
        class SwitchableTranslator:
            def __init__(self) -> None:
                self.model_key = "translategemma-4b"
                self.installed = {"translategemma-4b", "hy-mt-1.8b"}
                self.loaded_key: str | None = "translategemma-4b"

            def is_installed(self, model_key: str | None = None) -> bool:
                return (model_key or self.model_key) in self.installed

            def installed_keys(self) -> list[str]:
                return sorted(self.installed)

            @property
            def is_loaded(self) -> bool:
                return self.loaded_key is not None

            def load(self, model_key: str | None = None) -> bool:
                key = model_key or self.model_key
                if key not in self.installed:
                    return False
                self.model_key = key
                self.loaded_key = key
                return True

            def unload(self) -> None:
                self.loaded_key = None

        worker = LiveWorker(translate_enabled=False)
        fake_tr = SwitchableTranslator()
        worker.translator = fake_tr  # type: ignore[assignment]
        worker.translate_enabled = True
        emitted: list[dict] = []
        worker._emit = emitted.append  # type: ignore[method-assign]

        # Switch to installed hy-mt-1.8b
        worker._handle_control_on_gpu(_ControlAction("set_translate_model", {"model": "hy-mt-1.8b"}))
        self.assertEqual(fake_tr.model_key, "hy-mt-1.8b")
        self.assertEqual(fake_tr.loaded_key, "hy-mt-1.8b")
        self.assertTrue(any(e.get("type") == "state" and e.get("translate_model") == "hy-mt-1.8b" for e in emitted))

        # Switch to uninstalled qwen3-1.7b keeps current model and warns
        emitted.clear()
        worker._handle_control_on_gpu(_ControlAction("set_translate_model", {"model": "qwen3-1.7b"}))
        self.assertEqual(fake_tr.model_key, "hy-mt-1.8b")
        self.assertTrue(any(e.get("type") == "status" and e.get("level") == "warn" for e in emitted))

    def test_hardware_ram_auto_detection_and_auto_profile(self) -> None:
        import os

        hw16 = recommend_hardware_defaults(16.0)
        self.assertEqual(hw16.preset, "16gb")
        self.assertEqual(hw16.stt_model, "cohere-nano-8bit")
        self.assertEqual(hw16.translate_model, "hy-mt-1.8b")
        self.assertEqual(hw16.profile, "eco")

        hw32 = recommend_hardware_defaults(32.0)
        self.assertEqual(hw32.preset, "standard")
        self.assertEqual(hw32.stt_model, "cohere-nano")
        self.assertEqual(hw32.translate_model, "translategemma-4b")
        self.assertEqual(hw32.profile, "standard")

        prev_ram = os.environ.get("GHOSTSUB_TOTAL_RAM_GB")
        prev_cache = os.environ.get("GHOSTSUB_MLX_CACHE_MB")
        try:
            os.environ.pop("GHOSTSUB_MLX_CACHE_MB", None)
            os.environ["GHOSTSUB_TOTAL_RAM_GB"] = "16"
            w16 = LiveWorker(profile="auto", translate_enabled=False)
            self.assertEqual(w16.profile, "eco")
            self.assertEqual(w16._resolve_cache_limit_mb(), 128)

            os.environ["GHOSTSUB_TOTAL_RAM_GB"] = "32"
            w32 = LiveWorker(profile="auto", translate_enabled=False)
            self.assertEqual(w32.profile, "standard")
            self.assertEqual(w32._resolve_cache_limit_mb(), 256)
        finally:
            if prev_ram is None:
                os.environ.pop("GHOSTSUB_TOTAL_RAM_GB", None)
            else:
                os.environ["GHOSTSUB_TOTAL_RAM_GB"] = prev_ram
            if prev_cache is None:
                os.environ.pop("GHOSTSUB_MLX_CACHE_MB", None)
            else:
                os.environ["GHOSTSUB_MLX_CACHE_MB"] = prev_cache

    def test_sentence_completion_helpers(self) -> None:
        self.assertTrue(is_sentence_complete("Hello world."))
        self.assertTrue(is_sentence_complete('He said "hello!"'))
        self.assertTrue(is_sentence_complete("今日はいい天気ですね。"))
        self.assertTrue(is_sentence_complete("本当ですか？"))
        self.assertFalse(is_sentence_complete("So if you want to understand"))
        self.assertFalse(is_sentence_complete("Talking to Dr."))
        self.assertFalse(is_sentence_complete("In the U.S."))
        self.assertEqual(join_sentence_parts("Hello", "world."), "Hello world.")
        self.assertEqual(join_sentence_parts("今日は", "いい天気です。"), "今日はいい天気です。")

    def test_sentence_coalescing_merges_and_flushes_on_timeout(self) -> None:
        class MockSTT:
            def __init__(self, texts: list[str]) -> None:
                self._texts = list(texts)
                self.model_key = "cohere-nano-8bit"

            def transcribe(self, samples: np.ndarray, *, language: str = "en") -> tuple[str, int]:
                return self._texts.pop(0), 20

            def installed_keys(self) -> list[str]:
                return ["cohere-nano-8bit"]

        class MockTranslator:
            def __init__(self) -> None:
                self.model_key = "hy-mt-1.8b"
                self.calls: list[str] = []

            def is_installed(self, model_key: str | None = None) -> bool:
                return True

            def installed_keys(self) -> list[str]:
                return ["hy-mt-1.8b"]

            @property
            def is_loaded(self) -> bool:
                return True

            def load(self, model_key: str | None = None) -> bool:
                return True

            def unload(self) -> None:
                pass

            def translate_stream(self, text: str, *, source_lang: str = "en", target_lang: str = "ko", should_abort=None):
                self.calls.append(text)
                yield f"TR({target_lang}): {text}", True, 50

        dummy_audio = np.ones(1600, dtype=np.float32) * 0.1

        # 1) Sentence mode: incomplete chunk + complete follow-up merge into ONE row & ONE translation
        w = LiveWorker(
            language="en",
            target_language="ko",
            translate_enabled=False,
            segmentation_mode="sentence",
            sentence_flush_timeout_s=1.4,
        )
        w.stt = MockSTT(["If you want to understand", "how it works."])  # type: ignore[assignment]
        tr = MockTranslator()
        w.translator = tr  # type: ignore[assignment]
        w.translate_enabled = True
        events: list[dict] = []
        w._emit = events.append  # type: ignore[method-assign]

        w._process_chunk(UtteranceChunk(utterance_id=1, audio=dummy_audio, is_final=True, duration_s=1.5))
        self.assertEqual(tr.calls, [])  # held waiting for sentence completion
        self.assertEqual(w._pending_id, 1)

        w._process_chunk(UtteranceChunk(utterance_id=2, audio=dummy_audio, is_final=True, duration_s=1.2))
        self.assertEqual(tr.calls, ["If you want to understand how it works."])
        tr_events = [e for e in events if e["type"] == "translation"]
        self.assertEqual(len(tr_events), 1)
        self.assertEqual(tr_events[0]["utterance_id"], 1)  # reused original row ID

        # 2) Timeout auto-flush translates incomplete clause after 1.4s silence
        w.stt = MockSTT(["An unfinished trailing thought"])  # type: ignore[assignment]
        tr.calls.clear()
        w._process_chunk(UtteranceChunk(utterance_id=3, audio=dummy_audio, is_final=True, duration_s=1.0))
        self.assertEqual(tr.calls, [])
        w._maintenance_tick(now=w._pending_updated_t + 1.5)
        self.assertEqual(tr.calls, ["An unfinished trailing thought"])
        self.assertIsNone(w._pending_id)

        # 3) Fast mode translates incomplete chunk immediately
        w_fast = LiveWorker(language="en", target_language="ja", translate_enabled=False, segmentation_mode="fast")
        w_fast.stt = MockSTT(["Quick partial phrase"])  # type: ignore[assignment]
        tr_fast = MockTranslator()
        w_fast.translator = tr_fast  # type: ignore[assignment]
        w_fast.translate_enabled = True
        w_fast._emit = lambda _: None  # type: ignore[method-assign]
        w_fast._process_chunk(UtteranceChunk(utterance_id=1, audio=dummy_audio, is_final=True, duration_s=1.0))
        self.assertEqual(tr_fast.calls, ["Quick partial phrase"])


if __name__ == "__main__":
    unittest.main()
