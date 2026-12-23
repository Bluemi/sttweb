"""Speech-to-text transcription with NVIDIA Parakeet TDT 0.6B v3 (Hugging Face Transformers).

The model is loaded lazily on first use and kept in memory. Long audio is split
into chunks (see :func:`sttweb.audio.chunk_audio`) so that a single forward pass
stays within the memory budget of a 16 GB GPU.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE, chunk_audio, duration_seconds
from .config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Word:
    """A single transcribed word with its time range in seconds."""

    word: str
    start: float
    end: float


@dataclass
class TranscriptionResult:
    text: str
    words: list[Word]
    duration: float


def tokens_to_words(token_timestamps: list[dict]) -> list[Word]:
    """Group token-level timestamps into words.

    ``token_timestamps`` is the list of ``{"token": str, "start": float, "end": float}``
    dicts returned by ``processor.decode(..., durations=...)``. Tokens are text
    chunks (they may contain spaces and punctuation); punctuation tokens carry a
    zero-length span at the end of the previous token.
    """
    words: list[Word] = []
    current: list[tuple[str, float, float]] = []

    def flush() -> None:
        if current:
            text = "".join(char for char, _, _ in current)
            start = current[0][1]
            end = max(end for _, _, end in current)
            if text.strip():
                words.append(Word(text, start, end))
            current.clear()

    for stamp in token_timestamps:
        token = stamp.get("token", "")
        start = float(stamp["start"])
        end = float(stamp["end"])
        for char in token:
            if char.isspace():
                flush()
            else:
                current.append((char, start, end))
    flush()
    return words


class Transcriber:
    """Loads the Parakeet model and transcribes 16 kHz mono float32 audio."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._processor = None
        self._device: str | None = None
        self._dtype = None
        self._load_lock = threading.Lock()

    # ------------------------------------------------------------------ info

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def dtype(self):
        return self._dtype

    # ----------------------------------------------------------------- model

    def _resolve_device_dtype(self) -> tuple[str, object]:
        import torch

        if self.settings.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.settings.device

        if device == "cpu":
            if self.settings.dtype not in ("auto", "fp32"):
                logger.warning("CPU inference requested with dtype=%s; using float32 instead.",
                               self.settings.dtype)
            return device, torch.float32

        dtype_name = self.settings.dtype
        if dtype_name == "auto":
            # bf16 requires Ampere or newer; T4 (Turing) falls back to fp16.
            return device, torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if dtype_name == "fp16":
            return device, torch.float16
        if dtype_name == "bf16":
            return device, torch.bfloat16
        return device, torch.float32

    def load(self) -> None:
        """Load model + processor (idempotent, thread-safe)."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForTDT, AutoProcessor

            device, dtype = self._resolve_device_dtype()
            logger.info("Loading model %s on %s (%s) - first start downloads ~2.4 GB ...",
                        self.settings.model_id, device, dtype)
            processor = AutoProcessor.from_pretrained(self.settings.model_id)
            model = AutoModelForTDT.from_pretrained(self.settings.model_id)
            model = model.to(device=device, dtype=dtype).eval()

            self._processor = processor
            self._model = model
            self._device = device
            self._dtype = dtype
            logger.info("Model loaded and ready.")

    # ---------------------------------------------------------- transcription

    def transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        """Transcribe 16 kHz mono float32 audio into text + word timestamps."""
        if audio.size == 0:
            raise ValueError("audio is empty")
        self.load()

        chunks = chunk_audio(audio, self.settings.chunk_seconds)
        if len(chunks) > 1:
            logger.info("Audio is %0.1f s long - transcribing in %d chunks of <= %0.0f s.",
                        duration_seconds(audio), len(chunks), self.settings.chunk_seconds)

        words: list[Word] = []
        for index, chunk in enumerate(chunks):
            offset = index * self.settings.chunk_seconds
            words.extend(self._transcribe_chunk(chunk, offset))

        text = " ".join(word.word for word in words)
        return TranscriptionResult(text=text, words=words, duration=duration_seconds(audio))

    def _transcribe_chunk(self, audio: np.ndarray, offset: float) -> list[Word]:
        import torch

        inputs = self._processor(audio, sampling_rate=SAMPLE_RATE)
        input_features = inputs["input_features"].to(device=self._device, dtype=self._dtype)
        attention_mask = inputs["attention_mask"].to(device=self._device)

        # Generation stops on its own when the encoder frames are exhausted; the
        # bound is only a safety net against the tiny model-agnostic default
        # (930 tokens), which would truncate long chunks. ~12 tokens/s of audio
        # is far above any realistic speech rate.
        max_new_tokens = int(duration_seconds(audio) * 12) + 256

        with torch.inference_mode():
            output = self._model.generate(
                input_features=input_features,
                attention_mask=attention_mask,
                return_dict_in_generate=True,
                max_new_tokens=max_new_tokens,
            )

        _, token_timestamps = self._processor.decode(
            output.sequences, durations=output.durations, skip_special_tokens=True
        )
        words = tokens_to_words(token_timestamps[0])
        if offset:
            words = [Word(w.word, w.start + offset, w.end + offset) for w in words]
        return words