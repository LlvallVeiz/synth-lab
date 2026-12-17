"""Feedback delay, chorus, and Schroeder reverb."""
from __future__ import annotations

import numpy as np

from .lfo import lfo_wave


def feedback_delay(samples: np.ndarray, delay_seconds: float, feedback: float = 0.35,
                   mix: float = 0.3, sample_rate: int = 44100) -> np.ndarray:
    """y[n] = x[n] + mix*d[n]; buffer write = x[n] + feedback*d[n].

    ``d[n]`` is the buffer content from ``delay_seconds`` ago, so an impulse
    repeats at exact multiples of the delay, decaying by ``feedback`` each
    repeat (times ``mix``). Feedback must be < 1 for stability.
    """
    if delay_seconds <= 0:
        raise ValueError("delay_seconds must be positive")
    if not 0.0 <= feedback < 1.0:
        raise ValueError("feedback must be in [0, 1) for a stable delay")
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be in [0, 1]")
    delay = max(1, int(round(delay_seconds * sample_rate)))
    buffer = np.zeros(delay)
    out = np.empty(len(samples), dtype=float)
    idx = 0
    for i, x in enumerate(samples):
        delayed = buffer[idx]
        out[i] = float(x) + mix * delayed
        buffer[idx] = float(x) + feedback * delayed
        idx = (idx + 1) % delay
    return out


def chorus(samples: np.ndarray, rate_hz: float = 0.8, depth_ms: float = 5.0,
           base_ms: float = 15.0, mix: float = 0.35,
           sample_rate: int = 44100) -> np.ndarray:
    """Chorus: mix the dry signal with a copy delayed by a modulated amount.

    Delay time = base_ms + depth_ms * lfo (milliseconds), read with linear
    interpolation. Defaults sweep 10-20 ms at 0.8 Hz.
    """
    if base_ms <= depth_ms:
        raise ValueError("base_ms must exceed depth_ms so delay stays positive")
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be in [0, 1]")
    n = len(samples)
    if n == 0:
        return samples.copy()
    lfo = lfo_wave(rate_hz, n / sample_rate, sample_rate)
    delay_samples = (base_ms + depth_ms * lfo) * sample_rate / 1000.0
    read_pos = np.arange(n) - delay_samples
    wet = np.interp(read_pos, np.arange(n), samples, left=0.0, right=0.0)
    return (1.0 - mix) * samples + mix * wet


class _Comb:
    """Feedback comb filter with a one-pole damper in the loop (Freeverb-style)."""

    def __init__(self, delay: int, feedback: float, damp: float):
        self.buffer = np.zeros(delay)
        self.idx = 0
        self.feedback = feedback
        self.damp = damp
        self._store = 0.0

    def process_sample(self, x: float) -> float:
        out = self.buffer[self.idx]
        self._store = out * (1.0 - self.damp) + self._store * self.damp
        self.buffer[self.idx] = x + self._store * self.feedback
        self.idx = (self.idx + 1) % len(self.buffer)
        return out


class _Allpass:
    def __init__(self, delay: int, gain: float = 0.5):
        self.buffer = np.zeros(delay)
        self.idx = 0
        self.gain = gain

    def process_sample(self, x: float) -> float:
        buffered = self.buffer[self.idx]
        out = -x + buffered
        self.buffer[self.idx] = x + buffered * self.gain
        self.idx = (self.idx + 1) % len(self.buffer)
        return out


# Classic Schroeder/Freeverb tunings at 44.1 kHz, scaled by sample rate.
_COMB_DELAYS_44K = (1557, 1617, 1491, 1422)
_ALLPASS_DELAYS_44K = (225, 556)


def schroeder_reverb(samples: np.ndarray, mix: float = 0.25, feedback: float = 0.84,
                     damp: float = 0.2, sample_rate: int = 44100) -> np.ndarray:
    """Schroeder reverb: 4 parallel damped feedback combs -> 2 series allpasses."""
    if not 0.0 <= mix <= 1.0:
        raise ValueError("mix must be in [0, 1]")
    if not 0.0 <= feedback < 1.0:
        raise ValueError("feedback must be in [0, 1)")
    scale = sample_rate / 44100.0
    combs = [_Comb(max(1, int(d * scale)), feedback, damp) for d in _COMB_DELAYS_44K]
    allpasses = [_Allpass(max(1, int(d * scale))) for d in _ALLPASS_DELAYS_44K]
    wet = np.empty(len(samples), dtype=float)
    for i, x in enumerate(samples):
        acc = sum(comb.process_sample(float(x)) for comb in combs) / len(combs)
        for ap in allpasses:
            acc = ap.process_sample(acc)
        wet[i] = acc
    return (1.0 - mix) * samples + mix * wet
