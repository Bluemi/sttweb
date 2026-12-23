#!/usr/bin/env python3

import numpy as np
import pytest

from sttweb.audio import SAMPLE_RATE
from sttweb.config import Settings
from sttweb.transcribe import Transcriber, Word, tokens_to_words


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