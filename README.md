# synth-lab

A subtractive-synthesis toolkit in Python (stdlib `wave` + NumPy): oscillators
→ filter → ADSR, with LFO modulation, feedback delay, chorus and Schroeder
reverb, preset patches, polyphonic note-sequence rendering to 16-bit PCM WAV,
and FFT analysis of the result.

## What's implemented

- **Oscillators** (`synth_lab/oscillators.py`) — sine, sawtooth, square, pulse
  (pulse-width parameter), triangle. Phase-accurate; a per-sample frequency
  array is integrated (`phase = cumsum(f)/fs`) so vibrato stays
  phase-continuous.
- **Notes** (`synth_lab/notes.py`) — equal temperament, A4 = MIDI 69 = 440 Hz,
  `f = 440 * 2**((m-69)/12)`; note-name parsing (`C4`, `F#3`, `Bb2`).
- **ADSR envelope** (`synth_lab/envelope.py`) — linear, sample-accurate
  attack/decay/sustain/release; release falls from whatever level the
  envelope had reached at gate-off.
- **Filters** (`synth_lab/filters.py`) — one-pole lowpass and RBJ biquad
  lowpass/highpass/bandpass with resonance Q, both stateful.
- **LFO** (`synth_lab/lfo.py`) — sine/triangle LFO routed to pitch (vibrato,
  depth in cents), filter cutoff (depth in octaves, coefficients retuned
  every 64 samples), or amplitude (tremolo, depth 0–1).
- **Effects** (`synth_lab/effects.py`) — feedback delay (feedback validated
  `< 1`), chorus (modulated delay, linear-interpolated read), and Schroeder
  reverb (4 parallel damped feedback combs → 2 series allpasses,
  Freeverb-style tunings scaled by sample rate).
- **Patches & rendering** (`synth_lab/patch.py`) — presets `bass`, `pad`,
  `pluck`, `lead`, `tremolo-keys`; polyphonic sequences of
  `(note, start, duration, velocity)` mixed and peak-normalised to 0.99, so
  the output is always within [-1, 1] (no clipping).
- **WAV I/O** (`synth_lab/wav_io.py`) — 16-bit PCM mono via stdlib `wave`;
  stereo files are downmixed on read.
- **Analysis** (`synth_lab/analysis.py`) — Hann-windowed FFT peak frequency,
  RMS, peak, duration.

### Honest limitation: aliasing

The sawtooth/square/pulse oscillators are *naive* (textbook) waveforms, not
band-limited. Their harmonics above Nyquist fold back as aliasing, audible as
inharmonic fizz at high pitches. A production synth would use PolyBLEP,
BLIT, or oversampling; here the naive forms keep the math transparent and
the tests exact. Sine and triangle are effectively clean at musical pitches.

## Formulas

**One-pole lowpass:** `y[n] = y[n-1] + alpha*(x[n] - y[n-1])` with
`alpha = 1 - exp(-2*pi*fc/fs)`. DC gain is exactly 1.

**RBJ biquad** (Audio EQ Cookbook): `w0 = 2*pi*fc/fs`,
`alpha = sin(w0)/(2Q)`, then per type (before normalising by `a0 = 1+alpha`):

| type | b0 | b1 | b2 |
|---|---|---|---|
| lowpass | (1-cos w0)/2 | 1-cos w0 | (1-cos w0)/2 |
| highpass | (1+cos w0)/2 | -(1+cos w0) | (1+cos w0)/2 |
| bandpass (0 dB peak) | alpha | 0 | -alpha |

with `a1 = -2 cos w0`, `a2 = 1 - alpha`, and
`y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]`.
DC gain `(b0+b1+b2)/(1+a1+a2)` is 1 for lowpass and 0 for highpass/bandpass
(both asserted in the tests).

**ADSR segments** (linear): attack `t/A` (0→1), decay
`1 - (1-S)*(t-A)/D` (1→S), sustain `S` until gate-off, release
`level_at_off * (1 - (t-gate)/R)` (→0).

**Vibrato:** `f(t) = f0 * 2**((depth_cents * lfo(t))/1200)`.
**Cutoff LFO:** `fc(t) = fc0 * 2**(depth_octaves * lfo(t))`.
**Tremolo:** gain `1 - depth/2 + (depth/2)*lfo(t)`.

**Feedback delay:** `y[n] = x[n] + mix*d[n]`, buffer write
`x[n] + feedback*d[n]` — an impulse repeats at exact multiples of the delay
time, decaying by `feedback` per repeat (verified sample-exactly in tests).

## Usage

```bash
pip install -r requirements.txt

python3 -m synth_lab preset                 # list all presets
python3 -m synth_lab preset lead            # show one preset
python3 -m synth_lab render --preset lead --out demo.wav
python3 -m synth_lab render --preset pad \
    --sequence "C4:0:1.5,E4:0:1.5,G4:0:1.5" --out pad.wav
python3 -m synth_lab tone --note A4 --waveform sawtooth --duration 1 --out tone.wav
python3 -m synth_lab analyze demo.wav
```

Sequences are comma-separated `note:start:duration[:velocity]` items
(seconds). Without `--sequence`, `render` plays a built-in demo melody
(C4 E4 G4 C5 G4 E4).

As a library:

```python
from synth_lab import get_preset, parse_sequence, render_sequence, write_wav

audio = render_sequence(get_preset("lead"),
                        parse_sequence("A4:0:0.5,C5:0.5:0.5,E5:1:1"))
write_wav("lead.wav", audio, 44100)
```

## Verified demo numbers

Measured on this code (Python 3.12, NumPy 1.26, 44.1 kHz):

```text
$ python3 -m synth_lab render --preset lead --out demo.wav
rendered preset 'lead' (6 notes) -> demo.wav
  duration       : 5.150 s (227115 samples @ 44100 Hz)
  peak           : 0.9900
  RMS            : 0.1722
  FFT peak freq  : 392.0 Hz        # G4, the longest-held demo note region

$ python3 -m synth_lab tone --note A4 --waveform sawtooth --duration 1 --out tone.wav
sawtooth A4 (MIDI 69, 440.00 Hz) 1s -> tone.wav
  peak           : 0.8000
  RMS            : 0.4619              # 0.8/sqrt(3), the sawtooth RMS
  FFT peak freq  : 440.0 Hz

$ python3 -m synth_lab render --preset pad --sequence "C4:0:1.5,E4:0:1.5,G4:0:1.5"
  duration       : 3.300 s, peak 0.9900, RMS 0.2034, FFT peak 329.7 Hz (E4)
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

55 tests, all passing: MIDI 69 = 440 Hz and note parsing, oscillator bounds
and exact period, ADSR endpoints/peak/sustain/release, one-pole DC gain and
monotonic step response, biquad DC gains (LP ≈ 1, HP/BP ≈ 0) and resonance,
delay echo timing/decay sample-exact, tremolo/vibrato/cutoff-LFO ranges,
polyphonic render bounds (8-note chord peak-normalised to 0.99, no clipping),
WAV round-trip, FFT peak matching the note, every preset rendering
non-silent, and CLI smoke tests.

## Layout

```text
synth_lab/
  notes.py        MIDI / equal temperament / note-name parsing
  oscillators.py  sine, sawtooth, square, pulse, triangle
  envelope.py     ADSR
  filters.py      one-pole + RBJ biquad
  lfo.py          LFO + pitch/cutoff/amplitude routing
  effects.py      feedback delay, chorus, Schroeder reverb
  patch.py        presets + polyphonic rendering
  wav_io.py       16-bit PCM WAV read/write
  analysis.py     FFT peak, RMS, peak, duration
  cli.py          render / preset / analyze / tone
tests/            unittest suite (55 tests)
```
