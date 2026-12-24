#!/usr/bin/env python3

import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sttweb.config import Settings
from sttweb.server import create_app
from sttweb.transcribe import TranscriptionResult, Word


class FakeTranscriber:
    """Stand-in for the Parakeet transcriber (no model/torch needed)."""

    def __init__(self, fail: bool = False):
        self.model_loaded = True
        self.device = "fake"
        self.fail = fail
        self.loads = 0
        self.calls = []

    def load(self):
        self.loads += 1

    def transcribe(self, audio):
        self.calls.append(audio.size)
        if self.fail:
            raise RuntimeError("boom")
        return TranscriptionResult(
            text="hello world",
            words=[Word("hello", 0.0, 0.5), Word("world", 0.6, 1.1)],
            duration=audio.size / 16000,
        )


@pytest.fixture
def client_factory(monkeypatch):
    """Bypass ffmpeg decoding: every upload becomes 1 s of synthetic audio."""
    monkeypatch.setattr(
        "sttweb.server.decode_audio",
        lambda data: np.zeros(SAMPLE_COUNT, dtype=np.float32),
    )

    def _make(settings: Settings | None = None, transcriber: FakeTranscriber | None = None):
        return TestClient(create_app(settings or Settings(), transcriber=transcriber or FakeTranscriber()))

    return _make


SAMPLE_COUNT = 16000  # 1 s @ 16 kHz


def test_health(client_factory):
    client = client_factory()
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["device"] == "fake"


def test_transcribe_success(client_factory):
    transcriber = FakeTranscriber()
    client = client_factory(transcriber=transcriber)
    resp = client.post("/api/transcribe", content=b"fake-audio-bytes")
    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "hello world"
    assert body["words"] == [
        {"word": "hello", "start": 0.0, "end": 0.5},
        {"word": "world", "start": 0.6, "end": 1.1},
    ]
    assert body["duration"] == 1.0
    assert transcriber.calls == [SAMPLE_COUNT]


def test_transcribe_empty_upload(client_factory):
    client = client_factory()
    resp = client.post("/api/transcribe", content=b"")
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"]


def test_transcribe_upload_too_large(client_factory):
    client = client_factory(Settings(max_upload_mb=1))
    resp = client.post("/api/transcribe", content=b"x" * (2 * 1024 * 1024))
    assert resp.status_code == 413
    assert "limit" in resp.json()["detail"]


def test_transcribe_audio_too_long(client_factory, monkeypatch):
    monkeypatch.setattr(
        "sttweb.server.decode_audio",
        lambda data: np.zeros(2 * SAMPLE_COUNT, dtype=np.float32),
    )
    client = client_factory(Settings(max_seconds=1.0))
    resp = client.post("/api/transcribe", content=b"fake-audio-bytes")
    assert resp.status_code == 400
    assert "long" in resp.json()["detail"]


def test_transcribe_model_failure_returns_500(client_factory):
    client = client_factory(transcriber=FakeTranscriber(fail=True))
    resp = client.post("/api/transcribe", content=b"fake-audio-bytes")
    assert resp.status_code == 500


def test_static_ui_is_served(client_factory):
    client = client_factory()
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Sprache-zu-Text" in resp.text
    assert resp.headers["cache-control"] == "no-cache"
    for path in ("/app.js", "/style.css"):
        asset = client.get(path)
        assert asset.status_code == 200
        assert asset.headers["cache-control"] == "no-cache"


def _basic_header(user: str, password: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def test_auth_protects_app_but_not_health(client_factory):
    settings = Settings(username="bob", password="s3cret")
    client = client_factory(settings, FakeTranscriber())

    # health stays reachable (used by Apache/Docker health checks)
    assert client.get("/api/health").status_code == 200

    # everything else requires login
    resp = client.get("/")
    assert resp.status_code == 401
    assert resp.headers["WWW-Authenticate"].startswith("Basic")

    resp = client.post("/api/transcribe", content=b"x")
    assert resp.status_code == 401

    # wrong credentials are rejected
    assert client.get("/", headers={"Authorization": _basic_header("bob", "wrong")}).status_code == 401
    assert client.get("/", headers={"Authorization": _basic_header("alice", "s3cret")}).status_code == 401
    assert client.get("/", headers={"Authorization": "Basic not-base64!!"}).status_code == 401

    # correct credentials work
    resp = client.get("/", headers={"Authorization": _basic_header("bob", "s3cret")})
    assert resp.status_code == 200
    resp = client.post(
        "/api/transcribe", content=b"x", headers={"Authorization": _basic_header("bob", "s3cret")}
    )
    assert resp.status_code == 200


def test_auth_disabled_by_default(client_factory):
    client = client_factory()
    assert client.get("/").status_code == 200


class FakeWhisperTranscriber(FakeTranscriber):
    """Stand-in for Whisper that records the enforced language."""

    def __init__(self):
        super().__init__()
        self.languages = []

    def transcribe(self, audio, language=None):
        self.languages.append(language)
        return super().transcribe(audio)


def test_health_reports_backend(client_factory):
    client = client_factory(Settings(backend="whisper"))
    assert client.get("/api/health").json()["backend"] == "whisper"


@pytest.mark.parametrize("url", ["/api/transcribe", "/api/transcribe?language="])
def test_whisper_defaults_to_ui_language_when_omitted(client_factory, url):
    transcriber = FakeWhisperTranscriber()
    client = client_factory(Settings(backend="whisper"), transcriber)
    resp = client.post(url, content=b"fake-audio-bytes")
    assert resp.status_code == 200
    assert transcriber.languages == ["de"]


@pytest.mark.parametrize("backend", ["parakeet", "whisper"])
def test_transcribe_rejects_unsupported_language(client_factory, backend):
    client = client_factory(Settings(backend=backend))
    resp = client.post("/api/transcribe?language=fr", content=b"fake-audio-bytes")
    assert resp.status_code == 400
    assert "language" in resp.json()["detail"]


def test_whisper_enforces_selected_language(client_factory):
    transcriber = FakeWhisperTranscriber()
    client = client_factory(Settings(backend="whisper"), transcriber)
    assert client.post("/api/transcribe?language=de", content=b"fake-audio-bytes").status_code == 200
    assert client.post("/api/transcribe?language=EN", content=b"fake-audio-bytes").status_code == 200
    assert transcriber.languages == ["de", "en"]


def test_parakeet_ignores_language_parameter(client_factory):
    transcriber = FakeTranscriber()
    client = client_factory(Settings(backend="parakeet"), transcriber)
    resp = client.post("/api/transcribe?language=de", content=b"fake-audio-bytes")
    assert resp.status_code == 200
    assert transcriber.calls == [SAMPLE_COUNT]
