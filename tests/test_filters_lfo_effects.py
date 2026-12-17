import math
import unittest

import numpy as np

from synth_lab.effects import chorus, feedback_delay, schroeder_reverb
from synth_lab.filters import Biquad, OnePoleLowpass, biquad_coefficients
from synth_lab.lfo import apply_tremolo, cutoff_track, lfo_wave, vibrato_freqs
from synth_lab.oscillators import oscillator

SR = 44100


class TestOnePole(unittest.TestCase):
    def test_alpha_formula(self):
        f = OnePoleLowpass(1000.0, SR)
        self.assertAlmostEqual(f.alpha, 1 - math.exp(-2 * math.pi * 1000 / SR), places=12)

    def test_dc_gain_unity_and_monotonic_step(self):
        f = OnePoleLowpass(1000.0, SR)
        out = f.process(np.ones(SR))  # 1 s of DC
        self.assertTrue(np.all(np.diff(out) >= 0))       # monotonic rise
        self.assertAlmostEqual(out[-1], 1.0, places=6)   # DC gain ~ 1

    def test_attenuates_high_frequency(self):
        sig = oscillator("sine", 10000.0, 0.2, SR)
        out = OnePoleLowpass(500.0, SR).process(sig)
        self.assertLess(np.max(np.abs(out[SR // 10:])), 0.1)

    def test_invalid_cutoff(self):
        with self.assertRaises(ValueError):
            OnePoleLowpass(SR, SR)


class TestBiquad(unittest.TestCase):
    def test_lowpass_dc_gain_unity(self):
        self.assertAlmostEqual(Biquad("lowpass", 1000.0, 0.7071, SR).dc_gain(), 1.0, places=9)

    def test_highpass_dc_gain_zero(self):
        self.assertAlmostEqual(Biquad("highpass", 1000.0, 0.7071, SR).dc_gain(), 0.0, places=9)

    def test_bandpass_dc_gain_zero(self):
        self.assertAlmostEqual(Biquad("bandpass", 1000.0, 1.0, SR).dc_gain(), 0.0, places=9)

    def test_lowpass_step_settles_to_one(self):
        out = Biquad("lowpass", 1000.0, 0.7071, SR).process(np.ones(SR))
        self.assertAlmostEqual(out[-1], 1.0, places=6)

    def test_highpass_blocks_dc_passes_high(self):
        dc = Biquad("highpass", 1000.0, 0.7071, SR).process(np.ones(SR))
        self.assertAlmostEqual(dc[-1], 0.0, places=6)
        sig = oscillator("sine", 8000.0, 0.2, SR)
        out = Biquad("highpass", 1000.0, 0.7071, SR).process(sig)
        self.assertGreater(np.max(np.abs(out[SR // 10:])), 0.9)

    def test_lowpass_attenuates_high(self):
        sig = oscillator("sine", 8000.0, 0.2, SR)
        out = Biquad("lowpass", 500.0, 0.7071, SR).process(sig)
        self.assertLess(np.max(np.abs(out[SR // 10:])), 0.05)

    def test_resonance_peak(self):
        # Higher Q -> larger response near cutoff than Butterworth Q.
        sig = oscillator("sine", 1000.0, 0.5, SR)
        flat = Biquad("lowpass", 1000.0, 0.7071, SR).process(sig)
        peaky = Biquad("lowpass", 1000.0, 8.0, SR).process(sig)
        tail = slice(SR // 4, None)
        self.assertGreater(np.max(np.abs(peaky[tail])), np.max(np.abs(flat[tail])) * 1.5)

    def test_coefficients_normalised(self):
        b0, b1, b2, a1, a2 = biquad_coefficients("lowpass", 1000.0, 0.7071, SR)
        self.assertAlmostEqual(b0, b2, places=12)  # symmetric numerator
        with self.assertRaises(ValueError):
            biquad_coefficients("notch", 1000.0, 1.0, SR)


class TestLFO(unittest.TestCase):
    def test_lfo_bounds_and_period(self):
        sig = lfo_wave(5.0, 1.0, SR)
        self.assertLessEqual(np.max(np.abs(sig)), 1.0)
        # 5 Hz over 1 s: value at t and t+0.2 s match.
        np.testing.assert_allclose(sig[: SR // 5], sig[SR // 5: 2 * SR // 5], atol=1e-9)

    def test_tremolo_modulates_amplitude(self):
        sig = np.ones(SR)
        out = apply_tremolo(sig, rate_hz=4.0, depth=1.0, sample_rate=SR)
        self.assertAlmostEqual(np.max(out), 1.0, places=2)
        self.assertAlmostEqual(np.min(out), 0.0, places=2)

    def test_tremolo_zero_depth_is_identity(self):
        sig = oscillator("sine", 440.0, 0.1, SR)
        np.testing.assert_allclose(apply_tremolo(sig, 4.0, 0.0, SR), sig)

    def test_vibrato_cents_range(self):
        freqs = vibrato_freqs(440.0, 5.0, 100.0, 1.0, SR)  # +/- 1 semitone
        self.assertAlmostEqual(np.max(freqs), 440.0 * 2 ** (1 / 12), delta=1.0)
        self.assertAlmostEqual(np.min(freqs), 440.0 * 2 ** (-1 / 12), delta=1.0)

    def test_cutoff_track_octaves(self):
        track = cutoff_track(1000.0, 1.0, 1.0, 1.0, SR)
        self.assertAlmostEqual(np.max(track), 2000.0, delta=10.0)
        self.assertAlmostEqual(np.min(track), 500.0, delta=10.0)


class TestEffects(unittest.TestCase):
    def test_delay_echo_timing_and_decay(self):
        impulse = np.zeros(SR)
        impulse[0] = 1.0
        out = feedback_delay(impulse, delay_seconds=0.1, feedback=0.5, mix=0.5, sample_rate=SR)
        d = int(round(0.1 * SR))
        self.assertAlmostEqual(out[0], 1.0, places=9)
        self.assertAlmostEqual(out[d], 0.5, places=9)        # mix * 1
        self.assertAlmostEqual(out[2 * d], 0.25, places=9)   # mix * feedback
        self.assertAlmostEqual(out[3 * d], 0.125, places=9)
        self.assertAlmostEqual(out[d // 2], 0.0, places=9)   # silence between echoes

    def test_delay_feedback_validation(self):
        with self.assertRaises(ValueError):
            feedback_delay(np.zeros(10), 0.1, feedback=1.0, sample_rate=SR)
        with self.assertRaises(ValueError):
            feedback_delay(np.zeros(10), 0.0, sample_rate=SR)

    def test_chorus_changes_signal_bounded(self):
        sig = oscillator("sine", 440.0, 0.5, SR)
        out = chorus(sig, sample_rate=SR)
        self.assertEqual(len(out), len(sig))
        self.assertFalse(np.allclose(out, sig))
        self.assertLessEqual(np.max(np.abs(out)), 1.0)

    def test_reverb_tail_after_impulse(self):
        impulse = np.zeros(SR)
        impulse[0] = 1.0
        out = schroeder_reverb(impulse, mix=0.5, sample_rate=SR)
        # Energy remains well after the impulse (comb tails), and decays.
        early = np.sqrt(np.mean(out[SR // 10: SR // 5] ** 2))
        late = np.sqrt(np.mean(out[-SR // 10:] ** 2))
        self.assertGreater(early, 0.0)
        self.assertLess(late, early)

    def test_reverb_mix_zero_is_dry(self):
        sig = oscillator("sine", 440.0, 0.1, SR)
        np.testing.assert_allclose(schroeder_reverb(sig, mix=0.0, sample_rate=SR), sig)


if __name__ == "__main__":
    unittest.main()
