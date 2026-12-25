# sherpa-onnx/python/tests/test_offline_tts_zipvoice_edit.py
#
# Copyright (c)  2026  Xiaomi Corporation

"""Use the files listed in python-api-examples/zipvoice-edit.py."""

import os
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import _sherpa_onnx as sherpa_onnx


class TestZipvoiceEdit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ.get("SHERPA_ONNX_TEST_MODELS", "/tmp/icefall-models"))
        model = root / "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
        cls.mfa = root / "english-mfa-v3.1.0"
        if not all(
            path.exists()
            for path in (
                model,
                cls.mfa,
                root / "vocos_24khz.onnx",
                root / "lexicon-en-us.txt",
            )
        ):
            raise unittest.SkipTest("ZipVoice or English MFA test model not installed")

        with wave.open(str(cls.mfa / "en.wav")) as f:
            cls.rate = f.getframerate()
            data = f.readframes(f.getnframes())
        cls.samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768

        zipvoice = sherpa_onnx.OfflineTtsZipvoiceModelConfig(
            tokens=str(model / "tokens.txt"),
            encoder=str(model / "encoder.int8.onnx"),
            decoder=str(model / "decoder.int8.onnx"),
            vocoder=str(root / "vocos_24khz.onnx"),
            lexicon=str(root / "lexicon-en-us.txt"),
            guidance_scale=3.0,
        )
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(zipvoice=zipvoice)
        )
        cls.tts = sherpa_onnx.OfflineTts(config)

    def setUp(self):
        self.config = sherpa_onnx.GenerationConfig()
        self.config.reference_audio = self.samples
        self.config.reference_sample_rate = self.rate
        self.config.reference_text = (
            "ask not what your {country} can do for you, "
            "ask what you can do for your country."
        )
        self.config.num_steps = 2

    def test_continuation_without_edit_options(self):
        self.config.reference_text = self.config.reference_text.replace(
            "{country}", "country"
        )
        audio = self.tts.generate("This is a test.", self.config)
        self.assertGreater(len(audio.samples), 0)
        self.assertLess(len(audio.samples), len(self.samples))

    def test_alignment(self):
        self.config.extra = {"edit_mfa_model_dir": str(self.mfa)}
        chunks = []

        def callback(samples, progress):
            chunks.append(samples)
            self.assertEqual(progress, 1)
            return 1

        audio = self.tts.generate("city", self.config, callback)
        self.assertEqual(len(chunks), 1)
        np.testing.assert_array_equal(chunks[0], audio.samples)
        self.assertEqual(audio.sample_rate, self.rate)
        self.assertEqual(len(audio.samples), len(self.samples))
        changed = np.flatnonzero(audio.samples != self.samples)
        self.assertGreater(len(changed), 0)
        self.assertAlmostEqual(changed[0] / self.rate, 0.84, delta=0.03)
        self.assertAlmostEqual(changed[-1] / self.rate, 1.22, delta=0.03)

    @patch.dict(os.environ, {"ZIPVOICE_MFA_MODEL_DIR": ""})
    def test_automatic_alignment_without_options(self):
        audio = self.tts.generate("city", self.config)
        self.assertEqual(len(audio.samples), len(self.samples))
        changed = np.flatnonzero(audio.samples != self.samples)
        self.assertAlmostEqual(changed[0] / self.rate, 0.84, delta=0.03)
        self.assertAlmostEqual(changed[-1] / self.rate, 1.22, delta=0.03)

    @patch.dict(os.environ, {"ZIPVOICE_MFA_MODEL_DIR": "missing-mfa-directory"})
    def test_missing_auto_model_does_not_generate_continuation(self):
        self.assertEqual(len(self.tts.generate("city", self.config).samples), 0)
        self.config.extra = {"edit_mfa_model_dir": str(self.mfa)}
        self.assertEqual(
            len(self.tts.generate("city", self.config).samples), len(self.samples)
        )

    def test_custom_duration_and_rate(self):
        samples = self.samples[::2]
        rate = self.rate // 2
        self.config.reference_sample_rate = rate
        self.config.reference_audio = samples
        self.config.extra = {
            "edit_start": "0.84",
            "edit_end": "1.22",
            "edit_duration": "0.51",
        }
        audio = self.tts.generate("city", self.config)
        self.assertEqual(audio.sample_rate, rate)
        start, end, count = [round(t * rate) for t in (0.84, 1.22, 0.51)]
        np.testing.assert_array_equal(audio.samples[:start], samples[:start])
        np.testing.assert_array_equal(audio.samples[start + count :], samples[end:])
        self.assertTrue(np.isfinite(audio.samples).all())

    @patch.dict(os.environ, {"ZIPVOICE_MFA_MODEL_DIR": ""})
    def test_first_and_last_words(self):
        first = (
            "{ask not} what your country can do for you, "
            "ask what you can do for your country."
        )
        last = (
            "ask not what your country can do for you, "
            "ask what you can do for your {country}."
        )
        for transcript, text, extra, start, end in [
            (first, "tell me", {}, 0.11, 0.63),
            (last, "city", {}, 3.21, 3.79),
            (first, "tell me", {"edit_end": "0.63"}, 0, 0.63),
            (last, "city", {"edit_start": "3.21"}, 3.21, len(self.samples) / self.rate),
        ]:
            with self.subTest(text=text, extra=extra):
                self.config.reference_text = transcript
                self.config.extra = extra
                audio = self.tts.generate(text, self.config)
                self.assertEqual(audio.sample_rate, self.rate)
                self.assertEqual(len(audio.samples), len(self.samples))
                self.assertTrue(np.isfinite(audio.samples).all())
                i, j = round(start * self.rate), round(end * self.rate)
                np.testing.assert_array_equal(audio.samples[:i], self.samples[:i])
                np.testing.assert_array_equal(audio.samples[j:], self.samples[j:])
                self.assertGreater(np.std(audio.samples[i:j]), 0)
                self.assertFalse(np.array_equal(audio.samples[i:j], self.samples[i:j]))

    def test_last_words_resampled_with_new_duration(self):
        self.config.reference_text = (
            "ask not what your country can do for you, "
            "ask what you can do for your {country}"
        )
        samples = self.samples[::2]
        rate = self.rate // 2
        self.config.reference_sample_rate = rate
        self.config.reference_audio = samples
        self.config.extra = {"edit_start": "3.21", "edit_duration": "0.427"}
        audio = self.tts.generate("city", self.config)
        start = round(3.21 * rate)
        self.assertEqual(audio.sample_rate, rate)
        self.assertEqual(len(audio.samples), start + round(0.427 * rate))
        np.testing.assert_array_equal(audio.samples[:start], samples[:start])
        self.assertTrue(np.isfinite(audio.samples).all())

    def test_invalid_or_cancelled_edit_has_no_partial_output(self):
        self.config.extra = {"edit_start": "0.84"}
        self.assertEqual(len(self.tts.generate("city", self.config).samples), 0)
        self.config.extra = {
            "edit_start": "0.84",
            "edit_end": "1.22",
            "step_progress": "1",
        }
        for invalid in ["", ".", "city xyzzyq"]:
            self.assertEqual(len(self.tts.generate(invalid, self.config).samples), 0)
        progress = []

        def stop(samples, p):
            self.assertEqual(len(samples), 0)
            progress.append(p)
            return 0

        audio = self.tts.generate("city", self.config, stop)
        self.assertEqual(len(audio.samples), 0)
        self.assertEqual(len(progress), 1)
        self.assertLess(progress[0], 1)


if __name__ == "__main__":
    unittest.main()
