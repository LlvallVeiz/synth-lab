"""16-bit PCM WAV read/write via the stdlib ``wave`` module (mono)."""
from __future__ import annotations

import wave

import numpy as np


def write_wav(path: str, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Write float samples in [-1, 1] as 16-bit PCM mono WAV."""
    clipped = np.clip(np.asarray(samples, dtype=float), -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV; returns (float samples in [-1, 1], sample rate).

    Stereo files are downmixed to mono by averaging the channels.
    """
    with wave.open(path, "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise ValueError(f"only 16-bit PCM WAV is supported, got sample width {width}")
    data = np.frombuffer(frames, dtype="<i2").astype(float) / 32767.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sample_rate
