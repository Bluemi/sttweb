#!/usr/bin/env python3

import numpy as np
import pytest

from sttweb.audio import SAMPLE_RATE
from sttweb.config import Settings
from sttweb.transcribe import (
    LEADING_PAD_SECONDS,
    Transcriber,
    WhisperTranscriber,
    Word,
    make_transcriber,
    tokens_to_words,
)


def test_tokens_to_words_basic():
    stamps = [
        {"token": "hello", "start": 0.10, "end": 0.50},
        {"token": " world", "start": 0.60, "end": 1.00},
        {"token": "!", "start": 1.00, "end": 1.00},
    ]
    words = tokens_to_words(stamps)
    assert [w.word for w in words] == ["hello", "world!"]
    assert words[0].start == pytest.approx(0.10)
    assert words[0].end == pytest.approx(0.50)
    assert words[1].start == pytest.approx(0.60)
    # punctuation span is zero-length at the end of the previous token
    assert words[1].end == pytest.approx(1.00)


def test_tokens_to_words_subword_tokens():
    stamps = [
        {"token": "un", "start": 0.0, "end": 0.2},
        {"token": "believable", "start": 0.2, "end": 0.8},
    ]
    words = tokens_to_words(stamps)
    assert [w.word for w in words] == ["unbelievable"]
    assert words[0].start == pytest.approx(0.0)
    assert words[0].end == pytest.approx(0.8)


def test_tokens_to_words_punctuation_attaches_to_previous_word():
    # TDT marks punctuation tokens with start == end == end of previous token
    stamps = [
        {"token": "end", "start": 1.0, "end": 1.5},
        {"token": ".", "start": 1.5, "end": 1.5},
        {"token": " next", "start": 1.6, "end": 2.0},
    ]
    words = tokens_to_words(stamps)
    assert [w.word for w in words] == ["end.", "next"]
    assert words[0].end == pytest.approx(1.5)
    assert words[1].start == pytest.approx(1.6)


def test_tokens_to_words_empty():
    assert tokens_to_words([]) == []
    assert tokens_to_words([{"token": " ", "start": 0.0, "end": 0.1}]) == []


def test_transcribe_offsets_chunk_timestamps(monkeypatch):
    transcriber = Transcriber(Settings(chunk_seconds=1.0))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_transcribe_chunk(audio, offset):
        calls.append((audio.size, offset))
        return [Word("w", offset + 0.1, offset + 0.2)]

    monkeypatch.setattr(transcriber, "_transcribe_chunk", fake_transcribe_chunk)

    audio = np.zeros(int(2.5 * SAMPLE_RATE), dtype=np.float32)  # 2.5 s -> 3 chunks
    result = transcriber.transcribe(audio)

    assert [size for size, _ in calls] == [SAMPLE_RATE, SAMPLE_RATE, int(0.5 * SAMPLE_RATE)]
    assert [offset for _, offset in calls] == [0.0, 1.0, 2.0]
    assert len(result.words) == 3
    assert result.words[2].start == pytest.approx(2.1)
    assert result.text == "w w w"
    assert result.duration == pytest.approx(2.5)


def test_transcribe_rejects_empty_audio(monkeypatch):
    transcriber = Transcriber(Settings())
    monkeypatch.setattr(transcriber, "load", lambda: None)
    with pytest.raises(ValueError):
        transcriber.transcribe(np.zeros(0, dtype=np.float32))


MUSIC = 1.0
SPEECH = 2.0


def make_audio(music_seconds: float, total_seconds: float) -> np.ndarray:
    """Audio with a music-only intro followed by speech (tagged by sample value)."""
    music = np.full(int(music_seconds * SAMPLE_RATE), MUSIC, dtype=np.float32)
    speech = np.full(int(total_seconds * SAMPLE_RATE) - music.size, SPEECH, dtype=np.float32)
    return np.concatenate([music, speech])


def fake_chunk_from_speech_onset(audio: np.ndarray, offset: float) -> list[Word]:
    """Stand-in for the model: emits a word 0.05 s after the first speech sample."""
    speech = np.flatnonzero(audio == SPEECH)
    if not speech.size:
        return []
    onset = offset + speech[0] / SAMPLE_RATE
    return [Word("hallo", onset + 0.05, onset + 0.45)]


def test_transcribe_trims_leading_music_and_shifts_timestamps(monkeypatch):
    transcriber = Transcriber(Settings(leading_trim_seconds=2.0))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_transcribe_chunk(audio, offset):
        calls.append((audio.size, offset, audio[0] if audio.size else None))
        return fake_chunk_from_speech_onset(audio, offset)

    monkeypatch.setattr(transcriber, "_transcribe_chunk", fake_transcribe_chunk)

    audio = make_audio(music_seconds=5.0, total_seconds=8.0)
    result = transcriber.transcribe(audio)

    trim = 5.05 - LEADING_PAD_SECONDS
    assert len(calls) == 2
    assert calls[0] == (audio.size, 0.0, MUSIC)
    assert calls[1][1] == 0.0
    assert calls[1][2] == MUSIC  # 0.25 s of music kept before the word onset
    assert calls[1][0] == audio.size - int(trim * SAMPLE_RATE)
    assert len(result.words) == 1
    assert result.words[0].word == "hallo"
    assert result.words[0].start == pytest.approx(5.05)
    assert result.words[0].end == pytest.approx(5.45)
    assert result.text == "hallo"
    assert result.duration == pytest.approx(8.0)


def test_transcribe_keeps_speech_at_the_very_start(monkeypatch):
    transcriber = Transcriber(Settings(leading_trim_seconds=2.0))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_transcribe_chunk(audio, offset):
        calls.append(audio.size)
        return fake_chunk_from_speech_onset(audio, offset)

    monkeypatch.setattr(transcriber, "_transcribe_chunk", fake_transcribe_chunk)

    audio = make_audio(music_seconds=0.0, total_seconds=8.0)
    result = transcriber.transcribe(audio)

    assert calls == [audio.size]  # nothing trimmed, no second pass
    assert result.words[0].start == pytest.approx(0.05)
    assert result.duration == pytest.approx(8.0)


def test_transcribe_no_trim_when_speech_starts_early(monkeypatch):
    transcriber = Transcriber(Settings(leading_trim_seconds=2.0))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_transcribe_chunk(audio, offset):
        calls.append(audio.size)
        return fake_chunk_from_speech_onset(audio, offset)

    monkeypatch.setattr(transcriber, "_transcribe_chunk", fake_transcribe_chunk)

    audio = make_audio(music_seconds=0.5, total_seconds=8.0)
    result = transcriber.transcribe(audio)

    # One pass, no duplicate transcription of the scanned prefix.
    assert calls == [audio.size]
    assert result.words[0].start == pytest.approx(0.55)
    assert result.duration == pytest.approx(8.0)


def test_transcribe_trim_scans_multiple_windows(monkeypatch):
    transcriber = Transcriber(Settings(leading_trim_seconds=2.0))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_transcribe_chunk(audio, offset):
        calls.append((audio.size, offset))
        return fake_chunk_from_speech_onset(audio, offset)

    monkeypatch.setattr(transcriber, "_transcribe_chunk", fake_transcribe_chunk)

    audio = make_audio(music_seconds=23.0, total_seconds=35.0)
    result = transcriber.transcribe(audio)

    # 20 s scan window: first window is all music, second window finds speech.
    assert calls[0] == (int(20 * SAMPLE_RATE), 0.0)
    assert calls[1] == (int(15 * SAMPLE_RATE), 20.0)
    assert calls[2][1] == 0.0  # trimmed retry
    assert result.words[0].start == pytest.approx(23.05)
    assert result.duration == pytest.approx(35.0)


def test_transcribe_falls_back_when_trimmed_retry_is_empty(monkeypatch):
    transcriber = Transcriber(Settings(leading_trim_seconds=2.0))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_transcribe_chunk(audio, offset):
        calls.append(audio.size)
        if len(calls) == 2:
            return []
        return fake_chunk_from_speech_onset(audio, offset)

    monkeypatch.setattr(transcriber, "_transcribe_chunk", fake_transcribe_chunk)

    audio = make_audio(music_seconds=5.0, total_seconds=8.0)
    result = transcriber.transcribe(audio)

    assert len(calls) == 3
    assert calls[2] == audio.size  # full audio transcribed as fallback
    assert result.words[0].start == pytest.approx(5.05)


def test_transcribe_leading_trim_can_be_disabled(monkeypatch):
    transcriber = Transcriber(Settings(leading_trim_seconds=0.0))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_transcribe_chunk(audio, offset):
        calls.append(audio.size)
        return fake_chunk_from_speech_onset(audio, offset)

    monkeypatch.setattr(transcriber, "_transcribe_chunk", fake_transcribe_chunk)

    audio = make_audio(music_seconds=5.0, total_seconds=8.0)
    result = transcriber.transcribe(audio)

    assert calls == [audio.size]
    assert result.words[0].start == pytest.approx(5.05)


def test_make_transcriber_selects_backend():
    assert isinstance(make_transcriber(Settings()), Transcriber)
    assert isinstance(make_transcriber(Settings(backend="whisper")), WhisperTranscriber)


def test_whisper_transcriber_forces_language_and_builds_word_timestamps(monkeypatch, caplog):
    transcriber = WhisperTranscriber(Settings(backend="whisper", model_id="openai/whisper-small"))
    monkeypatch.setattr(transcriber, "load", lambda: None)

    calls = []

    def fake_pipe(audio, **kwargs):
        calls.append((audio.size, kwargs))
        # Whisper calls monitor_progress with a (batch, 2) tensor of
        # (current_frame, total_frames); numpy works for this fake too.
        kwargs["monitor_progress"](np.array([[50.0, 100.0]]))
        return {
            "text": "Hallo Welt!",
            "chunks": [
                {"text": " Hallo", "timestamp": (0.1, 0.5)},
                {"text": " Welt!", "timestamp": (0.6, 1.1)},
                {"text": "  ", "timestamp": (1.1, 1.1)},
            ],
        }

    transcriber._pipe = fake_pipe
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    with caplog.at_level("INFO", logger="sttweb.transcribe"):
        result = transcriber.transcribe(audio, language="de")

    assert len(calls) == 1
    assert calls[0][0] == SAMPLE_RATE
    assert calls[0][1]["return_timestamps"] == "word"
    assert calls[0][1]["language"] == "de"
    assert calls[0][1]["task"] == "transcribe"
    assert "Whisper progress (language=de): 50%" in caplog.text
    assert "Whisper transcription finished: 2 words" in caplog.text
    assert result.words == [Word("Hallo", 0.1, 0.5), Word("Welt!", 0.6, 1.1)]
    assert result.text == "Hallo Welt!"
    assert result.duration == pytest.approx(1.0)


@pytest.mark.parametrize("language", [None, "", "fr", "DE"])
def test_whisper_transcriber_rejects_invalid_language(language):
    transcriber = WhisperTranscriber(Settings(backend="whisper"))
    with pytest.raises(ValueError, match="language"):
        transcriber.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language=language)

