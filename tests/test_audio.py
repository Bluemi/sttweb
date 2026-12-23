#!/usr/bin/env python3

import math
import shutil
import struct
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

from sttweb.audio import SAMPLE_RATE, AudioError, chunk_audio, decode_audio, duration_seconds

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def make_wav(seconds: float = 1.0, freq: float = 440.0, rate: int = SAMPLE_RATE) -> bytes:
    """Generate a mono 16-bit PCM WAV file in memory."""
    n = int(seconds * rate)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = Path(f.name)
    try:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            frames = b"".join(
                struct.pack("<h", int(0.9 * 32767 * math.sin(2 * math.pi * freq * i / rate)))
                for i in range(n)
            )
            w.writeframes(frames)
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


@needs_ffmpeg
def test_decode_wav_resamples_to_16k_mono():
    data = make_wav(seconds=2.0, rate=44100)
    audio = decode_audio(data)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    # 2 s @ 44.1 kHz -> ~32000 samples @ 16 kHz (allow resampler tolerance)
    assert abs(audio.size - 2 * SAMPLE_RATE) < 0.1 * SAMPLE_RATE
    assert audio.max() > 0.1  # signal is not silent


@needs_ffmpeg
def test_decode_garbage_raises_audio_error():
    with pytest.raises(AudioError):
        decode_audio(b"this is not audio data at all")


@needs_ffmpeg
def test_decode_empty_raises_audio_error():
    with pytest.raises(AudioError):
        decode_audio(b"")


def test_chunk_audio_single():
    audio = np.zeros(5 * SAMPLE_RATE, dtype=np.float32)
    chunks = chunk_audio(audio, 300.0)
    assert len(chunks) == 1
    assert chunks[0] is audio


def test_chunk_audio_splits():
    audio = np.arange(25 * SAMPLE_RATE, dtype=np.float32)
    chunks = chunk_audio(audio, 10.0)
    assert [len(c) for c in chunks] == [10 * SAMPLE_RATE] * 2 + [5 * SAMPLE_RATE]
    # chunks are contiguous slices of the original
    assert np.array_equal(np.concatenate(chunks), audio)


def test_duration_seconds():
    assert duration_seconds(np.zeros(SAMPLE_RATE, dtype=np.float32)) == pytest.approx(1.0)
    assert duration_seconds(np.zeros(0, dtype=np.float32)) == 0.0