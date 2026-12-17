import os
import tempfile
import unittest

import numpy as np

from synth_lab.analysis import analyze
from synth_lab.cli import main
from synth_lab.oscillators import oscillator
from synth_lab.patch import PRESETS, get_preset, parse_sequence, render_note, render_sequence
from synth_lab.wav_io import read_wav, write_wav

SR = 44100


class TestRender(unittest.TestCase):
    def test_parse_sequence(self):
        events = parse_sequence("C4:0:0.5, E4:0.5:0.5:0.8, 69:1:1")
        self.assertEqual(events[0], (60, 0.0, 0.5, 1.0))
        self.assertEqual(events[1], (64, 0.5, 0.5, 0.8))
        self.assertEqual(events[2][0], 69)

    def test_parse_sequence_invalid(self):
        with self.assertRaises(ValueError):
            parse_sequence("C4:0")
        with self.assertRaises(ValueError):
            parse_sequence("")

    def test_every_preset_renders_non_silent(self):
        for name in PRESETS:
            audio = render_sequence(get_preset(name), [(60, 0.0, 0.5, 1.0)], SR)
            self.assertGreater(np.max(np.abs(audio)), 0.1, name)
            self.assertLessEqual(np.max(np.abs(audio)), 1.0, name)

    def test_polyphonic_mix_no_clipping(self):
        # A loud 8-note chord must still stay within [-1, 1].
        events = [(60 + i, 0.0, 1.0, 1.0) for i in (0, 4, 7, 12, 16, 19, 24, 28)]
        audio = render_sequence(get_preset("lead"), events, SR)
        self.assertLessEqual(np.max(np.abs(audio)), 1.0)
        self.assertAlmostEqual(np.max(np.abs(audio)), 0.99, places=6)  # peak-normalised

    def test_velocity_scales_voice(self):
        patch = get_preset("bass")
        loud = render_note(patch, 45, 0.5, velocity=1.0, sample_rate=SR)
        quiet = render_note(patch, 45, 0.5, velocity=0.5, sample_rate=SR)
        self.assertAlmostEqual(np.max(np.abs(quiet)), np.max(np.abs(loud)) / 2, places=9)

    def test_unknown_preset(self):
        with self.assertRaises(ValueError):
            get_preset("wobble")


class TestWavAndAnalysis(unittest.TestCase):
    def test_wav_round_trip(self):
        sig = 0.5 * oscillator("sine", 440.0, 0.25, SR)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.wav")
            write_wav(path, sig, SR)
            back, rate = read_wav(path)
        self.assertEqual(rate, SR)
        self.assertEqual(len(back), len(sig))
        # 16-bit quantisation error is below 1/32767.
        self.assertLess(np.max(np.abs(back - sig)), 2 / 32767)

    def test_fft_peak_matches_note(self):
        sig = oscillator("sine", 440.0, 1.0, SR)
        stats = analyze(sig, SR)
        self.assertAlmostEqual(stats["peak_frequency_hz"], 440.0, delta=2.0)
        self.assertAlmostEqual(stats["duration_seconds"], 1.0, places=9)
        self.assertAlmostEqual(stats["peak"], 1.0, places=3)
        self.assertAlmostEqual(stats["rms"], 1 / np.sqrt(2), places=3)

    def test_analyze_empty_raises(self):
        with self.assertRaises(ValueError):
            analyze(np.zeros(0), SR)


class TestCLI(unittest.TestCase):
    def test_preset_list_and_show(self):
        self.assertEqual(main(["preset"]), 0)
        self.assertEqual(main(["preset", "lead"]), 0)

    def test_render_and_analyze_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "demo.wav")
            self.assertEqual(main(["render", "--preset", "pluck",
                                   "--sequence", "C4:0:0.4,E4:0.5:0.4",
                                   "--out", out]), 0)
            self.assertTrue(os.path.getsize(out) > 44)
            self.assertEqual(main(["analyze", out]), 0)

    def test_tone_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "tone.wav")
            self.assertEqual(main(["tone", "--note", "A4", "--duration", "0.2",
                                   "--out", out]), 0)
            samples, rate = read_wav(out)
            self.assertEqual(rate, SR)
            self.assertAlmostEqual(analyze(samples, rate)["peak_frequency_hz"],
                                   440.0, delta=10.0)


if __name__ == "__main__":
    unittest.main()
