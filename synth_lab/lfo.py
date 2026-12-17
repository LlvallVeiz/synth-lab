"""Low-frequency oscillator and its three modulation targets."""
from __future__ import annotations

import numpy as np

from .oscillators import waveform

LFO_TARGETS = ("pitch", "cutoff", "amplitude")
LFO_SHAPES = ("sine", "triangle")


def lfo_wave(rate_hz: float, duration: float, sample_rate: int = 44100,
             shape: str = "sine", phase0: float = 0.0) -> np.ndarray:
    """Bipolar LFO in [-1, 1]."""
    if rate_hz < 0:
        raise ValueError("rate_hz must be >= 0")
    if shape not in LFO_SHAPES:
        raise ValueError(f"unknown LFO shape {shape!r}; choose from {LFO_SHAPES}")
    n = int(round(duration * sample_rate))
    phase = phase0 + rate_hz * np.arange(n) / sample_rate
    return waveform(phase, shape)


def apply_tremolo(samples: np.ndarray, rate_hz: float, depth: float,
                  sample_rate: int = 44100, shape: str = "sine") -> np.ndarray:
    """Amplitude modulation: gain = 1 - depth/2 + (depth/2)*lfo, depth in [0,1].

    Depth 1 swings the gain between 0 and 1; depth 0 leaves audio unchanged.
    """
    if not 0.0 <= depth <= 1.0:
        raise ValueError("tremolo depth must be in [0, 1]")
    duration = len(samples) / sample_rate
    lfo = lfo_wave(rate_hz, duration, sample_rate, shape)
    gain = 1.0 - depth / 2.0 + (depth / 2.0) * lfo[: len(samples)]
    return samples * gain


def vibrato_freqs(base_freq: float, rate_hz: float, depth_cents: float,
                  duration: float, sample_rate: int = 44100,
                  shape: str = "sine") -> np.ndarray:
    """Per-sample frequency: f * 2**((depth_cents * lfo) / 1200)."""
    lfo = lfo_wave(rate_hz, duration, sample_rate, shape)
    return base_freq * 2.0 ** ((depth_cents * lfo) / 1200.0)


def cutoff_track(base_cutoff: float, rate_hz: float, depth_octaves: float,
                 duration: float, sample_rate: int = 44100,
                 shape: str = "sine") -> np.ndarray:
    """Per-sample cutoff: fc * 2**(depth_octaves * lfo), clipped to Nyquist."""
    lfo = lfo_wave(rate_hz, duration, sample_rate, shape)
    track = base_cutoff * 2.0 ** (depth_octaves * lfo)
    return np.clip(track, 20.0, sample_rate / 2.0 - 20.0)
