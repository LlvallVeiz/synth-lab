"""Sample-accurate linear ADSR envelope."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ADSR:
    attack: float = 0.01    # seconds, 0 -> 1
    decay: float = 0.1      # seconds, 1 -> sustain
    sustain: float = 0.7    # level in [0, 1]
    release: float = 0.2    # seconds, gate-off level -> 0

    def __post_init__(self):
        if min(self.attack, self.decay, self.release) < 0:
            raise ValueError("attack/decay/release must be >= 0")
        if not 0.0 <= self.sustain <= 1.0:
            raise ValueError("sustain must be in [0, 1]")

    def _gate_level(self, t: np.ndarray) -> np.ndarray:
        """Level while the gate is held, at times t (seconds since note-on)."""
        env = np.full_like(t, self.sustain, dtype=float)
        if self.decay > 0:
            in_decay = (t >= self.attack) & (t < self.attack + self.decay)
            env[in_decay] = 1.0 - (1.0 - self.sustain) * (t[in_decay] - self.attack) / self.decay
        else:
            env[t >= self.attack] = self.sustain
        if self.attack > 0:
            in_attack = t < self.attack
            env[in_attack] = t[in_attack] / self.attack
        else:  # zero attack: jump straight to the peak
            env[t == 0] = 1.0
        return env

    def generate(self, gate_duration: float, sample_rate: int = 44100) -> np.ndarray:
        """Envelope for a note held ``gate_duration`` s, plus the release tail.

        Total length is gate_duration + release. The release falls linearly
        from whatever level the envelope had reached at gate-off (which may
        be mid-attack or mid-decay for very short notes) down to 0.
        """
        if gate_duration < 0:
            raise ValueError("gate_duration must be >= 0")
        total = gate_duration + self.release
        n = int(round(total * sample_rate))
        if n == 0:
            return np.zeros(0)
        t = np.arange(n) / sample_rate
        env = self._gate_level(t)
        level_at_off = float(self._gate_level(np.array([gate_duration]))[0])
        if self.release > 0:
            in_release = t >= gate_duration
            env[in_release] = level_at_off * np.maximum(
                0.0, 1.0 - (t[in_release] - gate_duration) / self.release
            )
        return np.clip(env, 0.0, 1.0)
