"""Phase-accurate naive oscillators.

These are textbook (non-band-limited) waveforms: sawtooth, square and pulse
therefore alias at high frequencies. That limitation is documented in the
README; a production synth would use PolyBLEP or oversampling.
"""
from __future__ import annotations

import numpy as np

WAVEFORMS = ("sine", "sawtooth", "square", "pulse", "triangle")


def waveform(phase_cycles: np.ndarray, kind: str, pulse_width: float = 0.5) -> np.ndarray:
    """Evaluate a waveform at phases given in cycles (1.0 = one period)."""
    if kind not in WAVEFORMS:
        raise ValueError(f"unknown waveform {kind!r}; choose from {WAVEFORMS}")
    if not 0.0 < pulse_width < 1.0:
        raise ValueError("pulse_width must be in (0, 1)")
    phase = np.asarray(phase_cycles, dtype=float)
    frac = phase - np.floor(phase)
    if kind == "sine":
        return np.sin(2.0 * np.pi * phase)
    if kind == "sawtooth":
        return 2.0 * frac - 1.0
    if kind == "square":
        return np.where(frac < 0.5, 1.0, -1.0)
    if kind == "pulse":
        return np.where(frac < pulse_width, 1.0, -1.0)
    # triangle: -1 at phase 0, +1 at phase 0.5, linear in between
    return np.where(frac < 0.5, 4.0 * frac - 1.0, 3.0 - 4.0 * frac)


def oscillator(
    kind: str,
    freq,
    duration: float,
    sample_rate: int = 44100,
    pulse_width: float = 0.5,
    phase0: float = 0.0,
) -> np.ndarray:
    """Generate ``duration`` seconds of ``kind``.

    ``freq`` may be a scalar (Hz) or a per-sample array (for vibrato), in
    which case phase is the cumulative sum of freq/sample_rate, keeping the
    waveform phase-continuous under frequency modulation.
    """
    if duration < 0:
        raise ValueError("duration must be >= 0")
    n = int(round(duration * sample_rate))
    if n == 0:
        return np.zeros(0)
    freq_arr = np.asarray(freq, dtype=float)
    if freq_arr.ndim == 0:
        phase = phase0 + float(freq_arr) * np.arange(n) / sample_rate
    else:
        if freq_arr.shape != (n,):
            raise ValueError(f"freq array must have shape ({n},), got {freq_arr.shape}")
        phase = phase0 + np.cumsum(freq_arr) / sample_rate - freq_arr[0] / sample_rate
    return waveform(phase, kind, pulse_width)
