import unittest

import numpy as np

from synth_lab.envelope import ADSR
from synth_lab.notes import freq_to_midi, midi_to_freq, note_to_freq, parse_note
from synth_lab.oscillators import oscillator, waveform

SR = 44100


class TestNotes(unittest.TestCase):
    def test_a4_is_440(self):
        self.assertAlmostEqual(midi_to_freq(69), 440.0, places=9)

    def test_octaves_double(self):
        self.assertAlmostEqual(midi_to_freq(81), 880.0, places=9)
        self.assertAlmostEqual(midi_to_freq(57), 220.0, places=9)

    def test_middle_c(self):
        self.assertEqual(parse_note("C4"), 60)
        self.assertAlmostEqual(note_to_freq("C4"), 261.6256, places=3)

    def test_sharp_and_flat(self):
        self.assertEqual(parse_note("F#3"), 54)
        self.assertEqual(parse_note("Bb2"), 46)
        self.assertEqual(parse_note("A#4"), parse_note("Bb4"))

    def test_lowercase_and_negative_octave(self):
        self.assertEqual(parse_note("c4"), 60)
        self.assertEqual(parse_note("C-1"), 0)

    def test_invalid_note(self):
        for bad in ("H4", "C", "4C", "C#", ""):
            with self.assertRaises(ValueError):
                parse_note(bad)

    def test_freq_to_midi_round_trip(self):
        self.assertAlmostEqual(freq_to_midi(440.0), 69.0, places=9)
        self.assertAlmostEqual(freq_to_midi(midi_to_freq(60)), 60.0, places=9)


class TestOscillators(unittest.TestCase):
    def test_all_waveforms_bounded(self):
        for kind in ("sine", "sawtooth", "square", "pulse", "triangle"):
            sig = oscillator(kind, 440.0, 0.1, SR)
            self.assertLessEqual(np.max(np.abs(sig)), 1.0, kind)
            self.assertEqual(len(sig), 4410)

    def test_sine_period(self):
        # 441 Hz at 44.1 kHz = exactly 100 samples per period.
        sig = oscillator("sine", 441.0, 0.01, SR)
        np.testing.assert_allclose(sig[:100], sig[100:200], atol=1e-9)
        self.assertAlmostEqual(sig[25], 1.0, places=9)  # quarter period peak

    def test_sawtooth_ramp(self):
        sig = waveform(np.array([0.0, 0.25, 0.5, 0.75]), "sawtooth")
        np.testing.assert_allclose(sig, [-1.0, -0.5, 0.0, 0.5])

    def test_square_and_pulse_duty(self):
        phase = np.linspace(0, 1, 1000, endpoint=False)
        square = waveform(phase, "square")
        self.assertAlmostEqual(np.mean(square > 0), 0.5, places=2)
        pulse = waveform(phase, "pulse", pulse_width=0.25)
        self.assertAlmostEqual(np.mean(pulse > 0), 0.25, places=2)

    def test_triangle_peaks(self):
        sig = waveform(np.array([0.0, 0.25, 0.5, 0.75]), "triangle")
        np.testing.assert_allclose(sig, [-1.0, 0.0, 1.0, 0.0])

    def test_invalid_waveform_and_pulse_width(self):
        with self.assertRaises(ValueError):
            oscillator("noise", 440.0, 0.1, SR)
        with self.assertRaises(ValueError):
            waveform(np.zeros(4), "pulse", pulse_width=1.5)

    def test_freq_array_phase_continuous(self):
        freqs = np.linspace(440.0, 880.0, SR // 10)
        sig = oscillator("sine", freqs, 0.1, SR)
        self.assertEqual(len(sig), len(freqs))
        self.assertLess(np.max(np.abs(np.diff(sig))), 0.2)  # no phase jumps


class TestADSR(unittest.TestCase):
    def setUp(self):
        self.env = ADSR(attack=0.1, decay=0.2, sustain=0.6, release=0.3)
        self.sig = self.env.generate(gate_duration=1.0, sample_rate=SR)

    def test_length_includes_release(self):
        self.assertEqual(len(self.sig), int(round(1.3 * SR)))

    def test_endpoints_and_peak(self):
        self.assertAlmostEqual(self.sig[0], 0.0, places=9)
        self.assertAlmostEqual(np.max(self.sig), 1.0, places=3)
        self.assertLess(self.sig[-1], 0.01)  # release ends at ~0

    def test_attack_peak_timing(self):
        peak_at = int(np.argmax(self.sig)) / SR
        self.assertAlmostEqual(peak_at, 0.1, delta=0.01)

    def test_sustain_level(self):
        sustain_sample = self.sig[int(0.8 * SR)]  # well after A+D, before gate-off
        self.assertAlmostEqual(sustain_sample, 0.6, places=6)

    def test_release_midpoint(self):
        # Halfway through release (1.15 s) level is half the sustain level.
        self.assertAlmostEqual(self.sig[int(1.15 * SR)], 0.3, delta=0.01)

    def test_short_gate_releases_from_current_level(self):
        sig = self.env.generate(gate_duration=0.05, sample_rate=SR)  # mid-attack
        self.assertAlmostEqual(np.max(sig), 0.5, delta=0.02)
        self.assertLess(sig[-1], 0.01)

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            ADSR(sustain=1.5)
        with self.assertRaises(ValueError):
            ADSR(attack=-0.1)


if __name__ == "__main__":
    unittest.main()
