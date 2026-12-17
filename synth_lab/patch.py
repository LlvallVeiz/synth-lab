"""Preset patches and polyphonic note-sequence rendering."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .effects import chorus, feedback_delay, schroeder_reverb
from .envelope import ADSR
from .filters import Biquad
from .lfo import apply_tremolo, cutoff_track, vibrato_freqs
from .notes import midi_to_freq, parse_note
from .oscillators import oscillator


@dataclass
class Patch:
    name: str
    waveform: str = "sawtooth"
    pulse_width: float = 0.5
    filter_type: str = "lowpass"
    cutoff: float = 2000.0
    resonance_q: float = 0.7071
    adsr: ADSR = field(default_factory=ADSR)
    lfo_target: str | None = None      # "pitch" | "cutoff" | "amplitude"
    lfo_rate: float = 5.0              # Hz
    lfo_depth: float = 0.0             # cents (pitch) / octaves (cutoff) / 0-1 (amp)
    delay_seconds: float = 0.0
    delay_feedback: float = 0.35
    delay_mix: float = 0.0
    chorus_mix: float = 0.0
    reverb_mix: float = 0.0
    gain: float = 0.8

    def describe(self) -> str:
        lines = [
            f"preset: {self.name}",
            f"  oscillator : {self.waveform}"
            + (f" (pulse width {self.pulse_width})" if self.waveform == "pulse" else ""),
            f"  filter     : {self.filter_type} cutoff={self.cutoff:g} Hz Q={self.resonance_q:g}",
            f"  ADSR       : A={self.adsr.attack:g}s D={self.adsr.decay:g}s "
            f"S={self.adsr.sustain:g} R={self.adsr.release:g}s",
        ]
        if self.lfo_target:
            unit = {"pitch": "cents", "cutoff": "octaves", "amplitude": "depth"}[self.lfo_target]
            lines.append(f"  LFO        : {self.lfo_rate:g} Hz -> {self.lfo_target} "
                         f"({self.lfo_depth:g} {unit})")
        fx = []
        if self.delay_mix:
            fx.append(f"delay {self.delay_seconds:g}s fb={self.delay_feedback:g} mix={self.delay_mix:g}")
        if self.chorus_mix:
            fx.append(f"chorus mix={self.chorus_mix:g}")
        if self.reverb_mix:
            fx.append(f"reverb mix={self.reverb_mix:g}")
        lines.append(f"  effects    : {', '.join(fx) if fx else 'none'}")
        lines.append(f"  gain       : {self.gain:g}")
        return "\n".join(lines)


PRESETS: dict[str, Patch] = {
    "bass": Patch(
        name="bass", waveform="sawtooth", cutoff=400.0, resonance_q=2.0,
        adsr=ADSR(attack=0.005, decay=0.15, sustain=0.6, release=0.1), gain=0.9,
    ),
    "pad": Patch(
        name="pad", waveform="triangle", cutoff=1200.0, resonance_q=0.7071,
        adsr=ADSR(attack=0.4, decay=0.3, sustain=0.8, release=0.8),
        lfo_target="cutoff", lfo_rate=0.2, lfo_depth=0.5,
        chorus_mix=0.35, reverb_mix=0.3, gain=0.7,
    ),
    "pluck": Patch(
        name="pluck", waveform="square", cutoff=2500.0, resonance_q=1.0,
        adsr=ADSR(attack=0.002, decay=0.25, sustain=0.0, release=0.05),
        delay_seconds=0.28, delay_feedback=0.3, delay_mix=0.2, gain=0.8,
    ),
    "lead": Patch(
        name="lead", waveform="sawtooth", cutoff=3500.0, resonance_q=1.5,
        adsr=ADSR(attack=0.01, decay=0.1, sustain=0.75, release=0.25),
        lfo_target="pitch", lfo_rate=5.5, lfo_depth=25.0,
        delay_seconds=0.375, delay_feedback=0.35, delay_mix=0.25,
        reverb_mix=0.15, gain=0.8,
    ),
    "tremolo-keys": Patch(
        name="tremolo-keys", waveform="pulse", pulse_width=0.3, cutoff=1800.0,
        adsr=ADSR(attack=0.01, decay=0.2, sustain=0.7, release=0.3),
        lfo_target="amplitude", lfo_rate=4.0, lfo_depth=0.7,
        chorus_mix=0.2, gain=0.75,
    ),
}


def get_preset(name: str) -> Patch:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from None


def render_note(patch: Patch, midi: int, gate_duration: float,
                velocity: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
    """Render one voice: oscillator -> filter -> ADSR (+ LFO), no effects."""
    if not 0.0 <= velocity <= 1.0:
        raise ValueError("velocity must be in [0, 1]")
    env = patch.adsr.generate(gate_duration, sample_rate)
    duration = len(env) / sample_rate
    base_freq = midi_to_freq(midi)
    if patch.lfo_target == "pitch" and patch.lfo_depth:
        freq = vibrato_freqs(base_freq, patch.lfo_rate, patch.lfo_depth, duration, sample_rate)
    else:
        freq = base_freq
    signal = oscillator(patch.waveform, freq, duration, sample_rate,
                        pulse_width=patch.pulse_width)
    signal = signal[: len(env)]
    filt = Biquad(patch.filter_type, patch.cutoff, patch.resonance_q, sample_rate)
    if patch.lfo_target == "cutoff" and patch.lfo_depth:
        track = cutoff_track(patch.cutoff, patch.lfo_rate, patch.lfo_depth,
                             duration, sample_rate)
        out = np.empty_like(signal)
        block = 64  # retune coefficients every 64 samples (~1.5 ms at 44.1 kHz)
        for start in range(0, len(signal), block):
            filt.set_cutoff(float(track[min(start, len(track) - 1)]))
            out[start:start + block] = filt.process(signal[start:start + block])
        signal = out
    else:
        signal = filt.process(signal)
    signal = signal * env
    if patch.lfo_target == "amplitude" and patch.lfo_depth:
        signal = apply_tremolo(signal, patch.lfo_rate, patch.lfo_depth, sample_rate)
    return signal * patch.gain * velocity


# A note in a sequence: (note name or MIDI number, start s, gate duration s, velocity)
NoteEvent = tuple


def parse_sequence(text: str) -> list[NoteEvent]:
    """Parse 'C4:0:0.5, E4:0.5:0.5:0.8' -> [(60, 0.0, 0.5, 1.0), ...].

    Each item is note:start:duration with an optional :velocity.
    """
    events = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) not in (3, 4):
            raise ValueError(f"bad sequence item {item!r}; expected note:start:duration[:velocity]")
        midi = parse_note(parts[0]) if not parts[0].lstrip("-").isdigit() else int(parts[0])
        start, duration = float(parts[1]), float(parts[2])
        velocity = float(parts[3]) if len(parts) == 4 else 1.0
        if start < 0 or duration <= 0:
            raise ValueError(f"bad timing in {item!r}")
        events.append((midi, start, duration, velocity))
    if not events:
        raise ValueError("empty sequence")
    return events


DEMO_MELODY = "C4:0:0.45,E4:0.5:0.45,G4:1.0:0.45,C5:1.5:0.9,G4:2.5:0.45,E4:3.0:0.9"


def render_sequence(patch: Patch, events: list[NoteEvent], sample_rate: int = 44100,
                    normalize: bool = True, fx_tail: float = 1.0) -> np.ndarray:
    """Mix note events polyphonically, apply the patch effects, peak-normalize.

    With ``normalize`` the peak is scaled to 0.99 (velocity balance between
    notes is preserved); the output is always within [-1, 1].
    """
    if not events:
        raise ValueError("no note events to render")
    end = max(start + dur + patch.adsr.release for _, start, dur, _ in events)
    has_fx = bool(patch.delay_mix or patch.chorus_mix or patch.reverb_mix)
    total = end + (fx_tail if has_fx else 0.0)
    mix = np.zeros(int(round(total * sample_rate)))
    for midi, start, duration, velocity in events:
        voice = render_note(patch, midi, duration, velocity, sample_rate)
        offset = int(round(start * sample_rate))
        stop = min(len(mix), offset + len(voice))
        mix[offset:stop] += voice[: stop - offset]
    if patch.delay_mix:
        mix = feedback_delay(mix, patch.delay_seconds, patch.delay_feedback,
                             patch.delay_mix, sample_rate)
    if patch.chorus_mix:
        mix = chorus(mix, mix=patch.chorus_mix, sample_rate=sample_rate)
    if patch.reverb_mix:
        mix = schroeder_reverb(mix, mix=patch.reverb_mix, sample_rate=sample_rate)
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 0 and (normalize or peak > 1.0):
        mix = mix * (0.99 / peak)
    return np.clip(mix, -1.0, 1.0)
