"""synth-lab: a subtractive-synthesis toolkit (oscillators, ADSR, RBJ
filters, LFO modulation, delay/chorus/Schroeder reverb, preset patches,
polyphonic WAV rendering and FFT analysis)."""

from .analysis import analyze
from .effects import chorus, feedback_delay, schroeder_reverb
from .envelope import ADSR
from .filters import Biquad, OnePoleLowpass, biquad_coefficients
from .lfo import apply_tremolo, cutoff_track, lfo_wave, vibrato_freqs
from .notes import midi_to_freq, note_to_freq, parse_note
from .oscillators import oscillator, waveform
from .patch import PRESETS, Patch, get_preset, parse_sequence, render_note, render_sequence
from .wav_io import read_wav, write_wav

__version__ = "0.1.0"

__all__ = [
    "ADSR", "Biquad", "OnePoleLowpass", "PRESETS", "Patch",
    "analyze", "apply_tremolo", "biquad_coefficients", "chorus",
    "cutoff_track", "feedback_delay", "get_preset", "lfo_wave",
    "midi_to_freq", "note_to_freq", "oscillator", "parse_note",
    "parse_sequence", "read_wav", "render_note", "render_sequence",
    "schroeder_reverb", "vibrato_freqs", "waveform", "write_wav",
]
