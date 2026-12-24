#!/usr/bin/env python3

import pytest

from sttweb.config import DEFAULT_MODEL, DEFAULT_WHISPER_MODEL, Settings


def test_defaults():
    s = Settings.from_env({})
    assert s.host == "127.0.0.1"
    assert s.port == 8000
    assert s.backend == "parakeet"
    assert not s.is_whisper
    assert s.model_id == DEFAULT_MODEL
    assert s.device == "auto"
    assert s.dtype == "auto"
    assert s.username == "sttweb"
    assert s.password == ""
    assert not s.auth_enabled
    assert s.chunk_seconds == 300.0
    assert s.leading_trim_seconds == 2.0
    assert s.max_seconds == 3600.0
    assert s.max_upload_mb == 200


def test_env_overrides():
    s = Settings.from_env({
        "STTWEB_HOST": "0.0.0.0",
        "STTWEB_PORT": "9000",
        "STTWEB_BACKEND": "PARAKEET",
        "STTWEB_MODEL": "nvidia/parakeet-tdt-0.6b-v2",
        "STTWEB_PASSWORD": "s3cret",
        "STTWEB_USERNAME": "bob",
        "STTWEB_CHUNK_SECONDS": "60",
        "STTWEB_LEADING_TRIM_SECONDS": "3.5",
        "STTWEB_MAX_SECONDS": "0",
        "STTWEB_MAX_UPLOAD_MB": "50",
        "STTWEB_DEVICE": "CPU",
        "STTWEB_DTYPE": "fp16",
        "STTWEB_LOG_LEVEL": "DEBUG",
    })
    assert s.host == "0.0.0.0"
    assert s.port == 9000
    assert s.model_id == "nvidia/parakeet-tdt-0.6b-v2"
    assert s.auth_enabled
    assert s.username == "bob"
    assert s.password == "s3cret"
    assert s.chunk_seconds == 60.0
    assert s.leading_trim_seconds == 3.5
    assert s.max_seconds == 0.0
    assert s.max_upload_mb == 50
    assert s.device == "cpu"
    assert s.dtype == "fp16"
    assert s.log_level == "debug"


@pytest.mark.parametrize("env", [
    {"STTWEB_PORT": "abc"},
    {"STTWEB_PORT": "0"},
    {"STTWEB_BACKEND": "faster-whisper"},
    {"STTWEB_DEVICE": "tpu"},
    {"STTWEB_DTYPE": "int8"},
    {"STTWEB_CHUNK_SECONDS": "0"},
    {"STTWEB_LEADING_TRIM_SECONDS": "-1"},
    {"STTWEB_MAX_SECONDS": "-5"},
    {"STTWEB_MAX_UPLOAD_MB": "0"},
])
def test_invalid_values_raise(env):
    with pytest.raises(ValueError):
        Settings.from_env(env)


def test_empty_password_disables_auth():
    s = Settings.from_env({"STTWEB_PASSWORD": ""})
    assert not s.auth_enabled


def test_whisper_backend_defaults_to_whisper_model():
    s = Settings.from_env({"STTWEB_BACKEND": "whisper"})
    assert s.backend == "whisper"
    assert s.is_whisper
    assert s.model_id == DEFAULT_WHISPER_MODEL == "openai/whisper-small"


def test_whisper_backend_allows_model_override():
    s = Settings.from_env({"STTWEB_BACKEND": "whisper", "STTWEB_MODEL": "openai/whisper-small"})
    assert s.is_whisper
    assert s.model_id == "openai/whisper-small"
