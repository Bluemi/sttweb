"""Audio helpers: decode arbitrary audio files to 16 kHz mono float32 via ffmpeg."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DECODE_TIMEOUT_SECONDS = 600


class AudioError(Exception):
    """Raised when audio cannot be decoded."""


def decode_audio(data: bytes) -> np.ndarray:
    """Decode audio bytes (any format ffmpeg understands) to mono float32 @ 16 kHz.

    Raises:
        AudioError: if ffmpeg is missing, the data cannot be decoded, or the
            result contains no audio samples.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError(
            "ffmpeg was not found on PATH. Install it (e.g. 'apt install ffmpeg' "
            "or the Docker image, which includes it)."
        )

    with tempfile.TemporaryDirectory(prefix="sttweb-") as tmp:
        # ffmpeg detects the format by content, the extension does not matter.
        path = Path(tmp) / "input"
        path.write_bytes(data)
        cmd = [
            ffmpeg,
            "-v", "error",
            "-i", str(path),
            "-map", "0:a:0",   # first audio stream only (ignores video in .mp4 etc.)
            "-vn",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=DECODE_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise AudioError("decoding the audio file timed out") from None

    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise AudioError(f"ffmpeg could not decode the file: {stderr or 'unknown error'}")

    audio = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)
    if audio.size == 0:
        raise AudioError("the file does not contain any audio samples")
    return audio


def duration_seconds(audio: np.ndarray) -> float:
    """Duration of a 16 kHz mono float32 array in seconds."""
    return audio.size / float(SAMPLE_RATE)


def chunk_audio(audio: np.ndarray, chunk_seconds: float) -> list[np.ndarray]:
    """Split audio into consecutive chunks of at most ``chunk_seconds``.

    Chunks are simple fixed-length slices (no overlap). Returns a single-element
    list if the audio already fits into one chunk.
    """
    if chunk_seconds <= 0:
        return [audio]
    max_samples = int(chunk_seconds * SAMPLE_RATE)
    if audio.size <= max_samples:
        return [audio]
    return [audio[i:i + max_samples] for i in range(0, audio.size, max_samples)]