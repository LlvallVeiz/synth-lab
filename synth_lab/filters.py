"""One-pole and RBJ biquad filters (stateful, sample-by-sample)."""
from __future__ import annotations

import math

import numpy as np

FILTER_TYPES = ("lowpass", "highpass", "bandpass")


def _check_cutoff(cutoff: float, sample_rate: int) -> None:
    if not 0.0 < cutoff < sample_rate / 2.0:
        raise ValueError(f"cutoff must be in (0, {sample_rate / 2.0}), got {cutoff}")


class OnePoleLowpass:
    """y[n] = y[n-1] + alpha * (x[n] - y[n-1]), alpha = 1 - exp(-2*pi*fc/fs)."""

    def __init__(self, cutoff: float, sample_rate: int = 44100):
        _check_cutoff(cutoff, sample_rate)
        self.cutoff = float(cutoff)
        self.sample_rate = sample_rate
        self.alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff / sample_rate)
        self._y = 0.0

    def reset(self) -> None:
        self._y = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        out = np.empty(len(samples), dtype=float)
        y, a = self._y, self.alpha
        for i, x in enumerate(samples):
            y += a * (float(x) - y)
            out[i] = y
        self._y = y
        return out


def biquad_coefficients(kind: str, cutoff: float, q: float, sample_rate: int = 44100):
    """RBJ Audio EQ Cookbook coefficients, normalised so a0 = 1.

    w0 = 2*pi*fc/fs, alpha = sin(w0)/(2Q), cos_w0 = cos(w0).
    Returns (b0, b1, b2, a1, a2) for
    y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2].
    Bandpass is the constant-0-dB-peak-gain variant.
    """
    if kind not in FILTER_TYPES:
        raise ValueError(f"unknown filter type {kind!r}; choose from {FILTER_TYPES}")
    _check_cutoff(cutoff, sample_rate)
    if q <= 0:
        raise ValueError("Q must be positive")
    w0 = 2.0 * math.pi * cutoff / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    if kind == "lowpass":
        b0, b1, b2 = (1 - cos_w0) / 2, 1 - cos_w0, (1 - cos_w0) / 2
    elif kind == "highpass":
        b0, b1, b2 = (1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2
    else:  # bandpass, constant 0 dB peak gain
        b0, b1, b2 = alpha, 0.0, -alpha
    a0, a1, a2 = 1 + alpha, -2 * cos_w0, 1 - alpha
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


class Biquad:
    """Stateful biquad; coefficients can be retuned (for cutoff LFO)."""

    def __init__(self, kind: str, cutoff: float, q: float = 0.7071, sample_rate: int = 44100):
        self.kind = kind
        self.q = q
        self.sample_rate = sample_rate
        self.set_cutoff(cutoff)
        self._x1 = self._x2 = self._y1 = self._y2 = 0.0

    def set_cutoff(self, cutoff: float) -> None:
        cutoff = min(max(cutoff, 10.0), self.sample_rate / 2.0 - 10.0)
        self.cutoff = cutoff
        self.b0, self.b1, self.b2, self.a1, self.a2 = biquad_coefficients(
            self.kind, cutoff, self.q, self.sample_rate
        )

    def reset(self) -> None:
        self._x1 = self._x2 = self._y1 = self._y2 = 0.0

    def dc_gain(self) -> float:
        """Gain at 0 Hz: (b0+b1+b2) / (1+a1+a2)."""
        return (self.b0 + self.b1 + self.b2) / (1.0 + self.a1 + self.a2)

    def process(self, samples: np.ndarray) -> np.ndarray:
        out = np.empty(len(samples), dtype=float)
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        x1, x2, y1, y2 = self._x1, self._x2, self._y1, self._y2
        for i, x in enumerate(samples):
            x = float(x)
            y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[i] = y
            x2, x1 = x1, x
            y2, y1 = y1, y
        self._x1, self._x2, self._y1, self._y2 = x1, x2, y1, y2
        return out
