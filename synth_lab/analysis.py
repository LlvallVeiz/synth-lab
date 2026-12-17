"""Basic signal analysis: FFT peak frequency, RMS, peak, duration."""
from __future__ import annotations

import numpy as np


def analyze(samples: np.ndarray, sample_rate: int = 44100) -> dict:
    samples = np.asarray(samples, dtype=float)
    if len(samples) == 0:
        raise ValueError("cannot analyze an empty signal")
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples ** 2)))
    # Hann window reduces spectral leakage before the FFT peak search.
    windowed = samples * np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(windowed))
    spectrum[0] = 0.0  # ignore DC
    peak_bin = int(np.argmax(spectrum))
    peak_freq = peak_bin * sample_rate / len(samples)
    return {
        "duration_seconds": len(samples) / sample_rate,
        "samples": len(samples),
        "sample_rate": sample_rate,
        "peak": peak,
        "rms": rms,
        "peak_frequency_hz": float(peak_freq),
    }
