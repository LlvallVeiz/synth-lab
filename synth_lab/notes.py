"""MIDI note numbers, equal-temperament frequencies, and note-name parsing."""
from __future__ import annotations

import re

A4_MIDI = 69
A4_FREQ = 440.0

_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")


def midi_to_freq(midi: float) -> float:
    """Equal temperament with A4 (MIDI 69) = 440 Hz: f = 440 * 2**((m-69)/12)."""
    return A4_FREQ * 2.0 ** ((float(midi) - A4_MIDI) / 12.0)


def freq_to_midi(freq: float) -> float:
    if freq <= 0:
        raise ValueError("frequency must be positive")
    import math

    return A4_MIDI + 12.0 * math.log2(freq / A4_FREQ)


def parse_note(name: str) -> int:
    """Parse a note name such as 'C4', 'F#3' or 'Bb2' to a MIDI number.

    C4 (middle C) is MIDI 60, so midi = 12 * (octave + 1) + semitone,
    adjusted by +1 for '#' and -1 for 'b'.
    """
    match = _NOTE_RE.match(name.strip())
    if not match:
        raise ValueError(f"invalid note name: {name!r} (expected e.g. C4, F#3, Bb2)")
    letter, accidental, octave = match.groups()
    midi = 12 * (int(octave) + 1) + _SEMITONES[letter.upper()]
    if accidental == "#":
        midi += 1
    elif accidental == "b":
        midi -= 1
    if not 0 <= midi <= 127:
        raise ValueError(f"note {name!r} is outside the MIDI range 0-127")
    return midi


def note_to_freq(name: str) -> float:
    return midi_to_freq(parse_note(name))
