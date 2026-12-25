"""Unit tests for GhostSub protocol, streaming VAD, translator template, and ~/Models hub."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np

from engine.config import SAMPLE_RATE, STT_CATALOG, VAD_SPEC, get_models_root
from engine.protocol import MSG_CTRL, MSG_PCM, decode_ctrl, decode_pcm, encode_ctrl, encode_pcm, read_frame
from engine.translator import build_translategemma_messages, clean_translation_output, compute_max_tokens
from engine.vad_stream import FRAME_SAMPLES, StreamingVADBuffer
from engine.worker import dedup_overlap_prefix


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

    def test_arbitrary_chunk_sizes(self) -> None:
        buf = StreamingVADBuffer(lambda frame: 0.9 if frame[0] > 0.1 else 0.0)
        # Push odd sizes (not multiples of FRAME_SAMPLES=512)
        out = []
        for _ in range(30):
            out.extend(buf.push(np.full(333, 0.25, dtype=np.float32)))
        for _ in range(30):
            out.extend(buf.push(np.zeros(333, dtype=np.float32)))
        self.assertTrue(any(c.is_final for c in out))
        self.assertEqual(FRAME_SAMPLES, 512)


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

    def test_compute_max_tokens_and_overlap_dedup(self) -> None:
        self.assertEqual(compute_max_tokens("はい。"), 24)
        self.assertGreater(compute_max_tokens("番組は文化放送ショッピングウェブサイトまで。"), 50)
        self.assertLessEqual(compute_max_tokens("あ" * 100), 96)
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
            finally:
                if prev is None:
                    os.environ.pop("AI_MODELS_DIR", None)
                else:
                    os.environ["AI_MODELS_DIR"] = prev


if __name__ == "__main__":
    unittest.main()
