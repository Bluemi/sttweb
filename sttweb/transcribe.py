"""Speech-to-text transcription with Parakeet TDT or Whisper (Hugging Face Transformers).

The model is loaded lazily on first use and kept in memory. Parakeet splits long
audio into chunks (see :func:`sttweb.audio.chunk_audio`) so that a single forward
pass stays within the memory budget of a 16 GB GPU; Whisper uses its own
long-form generation. Both backends return word-level timestamps.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE, chunk_audio, duration_seconds
from .config import Settings, VALID_LANGUAGES

logger = logging.getLogger(__name__)

# When trimming a leading music/silence intro, keep this much audio before the
# first detected word so its onset is not cut off.
LEADING_PAD_SECONDS = 0.25
# Scan the beginning in short windows to locate the first word before running
# the full transcription (or the trimmed retry).
DETECT_WINDOW_SECONDS = 20.0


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


def resolve_device_dtype(settings: Settings) -> tuple[str, object]:
    """Resolve the torch device and dtype from settings."""
    import torch

    if settings.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = settings.device

    if device == "cpu":
        if settings.dtype not in ("auto", "fp32"):
            logger.warning("CPU inference requested with dtype=%s; using float32 instead.",
                           settings.dtype)
        return device, torch.float32

    dtype_name = settings.dtype
    if dtype_name == "auto":
        # bf16 requires Ampere or newer; T4 (Turing) falls back to fp16.
        return device, torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dtype_name == "fp16":
        return device, torch.float16
    if dtype_name == "bf16":
        return device, torch.bfloat16
    return device, torch.float32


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
        return resolve_device_dtype(self.settings)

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
        """Transcribe 16 kHz mono float32 audio into text + word timestamps.

        If the audio starts with non-speech (e.g. a music intro), the first
        words are located with the same model and the leading part is trimmed
        before transcribing the rest, so language detection is not thrown off
        by the intro. Timestamps still refer to the original audio.
        """
        if audio.size == 0:
            raise ValueError("audio is empty")
        self.load()

        trim_seconds, words, scanned_samples = self._scan_for_leading_speech(audio)
        if trim_seconds:
            logger.info("First speech detected at %0.1f s - trimming %0.1f s of leading audio "
                        "and transcribing again.", trim_seconds + LEADING_PAD_SECONDS, trim_seconds)
            words = self._transcribe_audio(audio[int(trim_seconds * SAMPLE_RATE):])
            if words:
                words = [Word(w.word, w.start + trim_seconds, w.end + trim_seconds) for w in words]
            else:
                logger.warning("Transcription of trimmed audio produced no words; "
                               "falling back to the original audio.")
                words = self._transcribe_audio(audio)
        else:
            # Reuse the words from the initial scan and transcribe only the rest.
            words.extend(self._transcribe_audio(
                audio[scanned_samples:], offset=scanned_samples / SAMPLE_RATE
            ))

        text = " ".join(word.word for word in words)
        return TranscriptionResult(text=text, words=words, duration=duration_seconds(audio))

    def _scan_for_leading_speech(self, audio: np.ndarray) -> tuple[float, list[Word], int]:
        """Locate leading non-speech with the same model; avoid duplicate work.

        Scans short windows from the start until the model emits its first word.
        If that word starts later than ``settings.leading_trim_seconds`` (e.g.
        after a music-only intro), returns a trim point just before it along
        with no words, so the caller re-transcribes the trimmed audio.
        Otherwise returns the words of the scanned prefix and its length so
        the caller can continue from there.
        """
        if self.settings.leading_trim_seconds <= 0:
            return 0.0, [], 0
        window_samples = int(min(self.settings.chunk_seconds, DETECT_WINDOW_SECONDS) * SAMPLE_RATE)
        for start in range(0, audio.size, window_samples):
            chunk_words = self._transcribe_chunk(audio[start:start + window_samples], start / SAMPLE_RATE)
            if chunk_words:
                first_start = min(w.start for w in chunk_words)
                if first_start > self.settings.leading_trim_seconds:
                    return max(0.0, first_start - LEADING_PAD_SECONDS), [], 0
                return 0.0, chunk_words, min(start + window_samples, audio.size)
        return 0.0, [], 0

    def _transcribe_audio(self, audio: np.ndarray, offset: float = 0.0) -> list[Word]:
        """Transcribe audio in chunks, returning timestamps offset by ``offset``."""
        if audio.size == 0:
            return []
        chunks = chunk_audio(audio, self.settings.chunk_seconds)
        if len(chunks) > 1:
            logger.info("Audio is %0.1f s long - transcribing in %d chunks of <= %0.0f s.",
                        duration_seconds(audio), len(chunks), self.settings.chunk_seconds)

        words: list[Word] = []
        for index, chunk in enumerate(chunks):
            chunk_offset = offset + index * self.settings.chunk_seconds
            if len(chunks) > 1:
                logger.info("Transcribing chunk %d/%d (offset %0.0f s) ...",
                            index + 1, len(chunks), chunk_offset)
            words.extend(self._transcribe_chunk(chunk, chunk_offset))
        return words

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


class WhisperTranscriber:
    """Loads a Hugging Face Whisper model and forces the UI-selected language.

    Unlike Parakeet (which auto-detects among 25 languages), Whisper is always
    called with ``language`` set to the frontend's ``de``/``en`` selection, so
    the spoken language cannot be misdetected. Word-level timestamps come from
    Whisper's alignment heads via the ASR pipeline with ``return_timestamps="word"``;
    long audio uses Whisper's built-in long-form generation.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._pipe = None
        self._device: str | None = None
        self._dtype = None
        self._load_lock = threading.Lock()

    @property
    def model_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def dtype(self):
        return self._dtype

    def load(self) -> None:
        """Load model + processor and build the ASR pipeline (idempotent, thread-safe)."""
        if self._pipe is not None:
            return
        with self._load_lock:
            if self._pipe is not None:
                return
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

            device, dtype = resolve_device_dtype(self.settings)
            logger.info("Loading Whisper model %s on %s (%s) ...",
                        self.settings.model_id, device, dtype)
            processor = AutoProcessor.from_pretrained(self.settings.model_id)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(self.settings.model_id)
            model = model.to(device=device, dtype=dtype).eval()
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=device,
                dtype=dtype,
            )
            self._device = device
            self._dtype = dtype
            logger.info("Whisper model loaded and ready.")

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> TranscriptionResult:
        """Transcribe 16 kHz mono float32 audio, forcing ``language`` ("de" or "en")."""
        if audio.size == 0:
            raise ValueError("audio is empty")
        if language not in VALID_LANGUAGES:
            raise ValueError(
                f"language must be one of {sorted(VALID_LANGUAGES)}, got {language!r}"
            )
        self.load()

        started = time.monotonic()
        total_seconds = duration_seconds(audio)
        logger.info("Transcribing %0.1f s of audio with Whisper (language=%s) ...",
                    total_seconds, language)

        feature_extractor = getattr(self._pipe, "feature_extractor", None)
        seconds_per_frame = (
            feature_extractor.hop_length / feature_extractor.sampling_rate
            if feature_extractor is not None else 0.01
        )
        last_log = 0.0
        last_pct = -10.0

        def monitor_progress(progress):
            """Called by Whisper long-form generation once per 30 s segment."""
            nonlocal last_log, last_pct
            done = float(progress[0, 0].item())
            total = float(progress[0, 1].item())
            if done <= 0:
                return  # initial callback before any segment has been processed
            pct = 100.0 * done / max(total, 1.0)
            elapsed = time.monotonic() - started
            # Log at least every 30 s of wall time or every 10% of progress,
            # so long files produce a steady stream of server-side updates.
            if elapsed - last_log < 30.0 and pct - last_pct < 10.0:
                return
            last_log, last_pct = elapsed, pct
            done_s, total_s = done * seconds_per_frame, total * seconds_per_frame
            rate = done_s / elapsed if elapsed > 0 else 0.0
            eta = (total_s - done_s) / rate if rate > 0 else 0.0
            logger.info("Whisper progress (language=%s): %0.0f%% (%0.0f/%0.0f s audio), "
                        "elapsed %0.0f s, ETA %0.0f s",
                        language, pct, done_s, total_s, elapsed, eta)

        result = self._pipe(
            audio,
            return_timestamps="word",
            language=language,
            task="transcribe",
            monitor_progress=monitor_progress,
        )
        words = [
            Word(str(chunk["text"]).strip(), float(chunk["timestamp"][0]), float(chunk["timestamp"][1]))
            for chunk in result.get("chunks", [])
            if str(chunk["text"]).strip()
        ]
        logger.info("Whisper transcription finished: %d words in %0.1f s.",
                    len(words), time.monotonic() - started)
        return TranscriptionResult(
            text=" ".join(word.word for word in words),
            words=words,
            duration=duration_seconds(audio),
        )


def make_transcriber(settings: Settings) -> Transcriber | WhisperTranscriber:
    """Create the transcriber matching ``settings.backend``."""
    if settings.is_whisper:
        return WhisperTranscriber(settings)
    return Transcriber(settings)
