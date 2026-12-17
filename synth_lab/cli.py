"""Command-line interface: render / preset / analyze / tone."""
from __future__ import annotations

import argparse
import sys

from .analysis import analyze
from .notes import note_to_freq, parse_note
from .oscillators import WAVEFORMS, oscillator
from .patch import DEMO_MELODY, PRESETS, get_preset, parse_sequence, render_sequence
from .wav_io import read_wav, write_wav


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synth-lab",
        description="Subtractive-synthesis toolkit: oscillators, ADSR, RBJ filters, "
                    "LFO, delay/chorus/reverb, preset patches, WAV render/analyze.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="render a note sequence with a preset to WAV")
    p_render.add_argument("--preset", default="lead", choices=sorted(PRESETS))
    p_render.add_argument("--sequence", default=DEMO_MELODY,
                          help="'C4:0:0.5,E4:0.5:0.5' note:start:duration[:velocity] "
                               "(default: built-in demo melody)")
    p_render.add_argument("--sample-rate", type=int, default=44100)
    p_render.add_argument("--out", default="demo.wav")

    p_preset = sub.add_parser("preset", help="list presets or show one")
    p_preset.add_argument("name", nargs="?", choices=sorted(PRESETS),
                          help="preset to show (omit to list all)")

    p_analyze = sub.add_parser("analyze", help="FFT peak / RMS / peak / duration of a WAV")
    p_analyze.add_argument("path")

    p_tone = sub.add_parser("tone", help="render a single raw oscillator tone to WAV")
    p_tone.add_argument("--note", default="A4")
    p_tone.add_argument("--waveform", default="sine", choices=WAVEFORMS)
    p_tone.add_argument("--duration", type=float, default=1.0)
    p_tone.add_argument("--sample-rate", type=int, default=44100)
    p_tone.add_argument("--out", default="tone.wav")
    return parser


def _print_stats(samples, sample_rate: int) -> None:
    stats = analyze(samples, sample_rate)
    print(f"  duration       : {stats['duration_seconds']:.3f} s "
          f"({stats['samples']} samples @ {stats['sample_rate']} Hz)")
    print(f"  peak           : {stats['peak']:.4f}")
    print(f"  RMS            : {stats['rms']:.4f}")
    print(f"  FFT peak freq  : {stats['peak_frequency_hz']:.1f} Hz")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "render":
            patch = get_preset(args.preset)
            events = parse_sequence(args.sequence)
            audio = render_sequence(patch, events, sample_rate=args.sample_rate)
            write_wav(args.out, audio, args.sample_rate)
            print(f"rendered preset '{patch.name}' ({len(events)} notes) -> {args.out}")
            _print_stats(audio, args.sample_rate)
        elif args.command == "preset":
            if args.name:
                print(get_preset(args.name).describe())
            else:
                for name in sorted(PRESETS):
                    print(get_preset(name).describe())
                    print()
        elif args.command == "analyze":
            samples, sample_rate = read_wav(args.path)
            print(f"{args.path}:")
            _print_stats(samples, sample_rate)
        elif args.command == "tone":
            midi = parse_note(args.note)
            freq = note_to_freq(args.note)
            audio = 0.8 * oscillator(args.waveform, freq, args.duration, args.sample_rate)
            write_wav(args.out, audio, args.sample_rate)
            print(f"{args.waveform} {args.note} (MIDI {midi}, {freq:.2f} Hz) "
                  f"{args.duration:g}s -> {args.out}")
            _print_stats(audio, args.sample_rate)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
