"""Configuration for sttweb, loaded from ``STTWEB_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

VALID_DEVICES = {"auto", "cpu", "cuda"}
VALID_DTYPES = {"auto", "fp16", "bf16", "fp32"}
VALID_BACKENDS = {"parakeet", "whisper"}
VALID_LANGUAGES = {"de", "en"}  # languages selectable in the web UI
DEFAULT_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
DEFAULT_WHISPER_MODEL = "openai/whisper-large-v3"


@dataclass(frozen=True)
class Settings:
    """All runtime configuration of the app."""

    host: str = "127.0.0.1"
    port: int = 8000
    backend: str = "parakeet"     # parakeet | whisper
    model_id: str = DEFAULT_MODEL
    device: str = "auto"          # auto | cpu | cuda
    dtype: str = "auto"           # auto | fp16 | bf16 | fp32
    username: str = "sttweb"      # basic-auth username (used when password is set)
    password: str = ""            # empty -> authentication disabled
    chunk_seconds: float = 300.0  # long audio is transcribed in chunks of this length
    leading_trim_seconds: float = 2.0  # trim leading non-speech if the first word starts later (0 = off)
    max_seconds: float = 3600.0   # reject audio longer than this (0 = unlimited)
    max_upload_mb: int = 200      # reject uploads larger than this
    log_level: str = "info"

    @property
    def auth_enabled(self) -> bool:
        return bool(self.password)

    @property
    def is_whisper(self) -> bool:
        return self.backend == "whisper"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ

        def value(name: str, default: str) -> str:
            raw = env.get("STTWEB_" + name)
            if raw is None:
                return default
            raw = raw.strip()
            return raw if raw else default

        def as_int(name: str, default: int, minimum: int | None = None,
                   maximum: int | None = None) -> int:
            raw = value(name, str(default))
            try:
                number = int(raw)
            except ValueError:
                raise ValueError(f"STTWEB_{name} must be an integer, got {raw!r}") from None
            if minimum is not None and number < minimum:
                raise ValueError(f"STTWEB_{name} must be >= {minimum}, got {number}")
            if maximum is not None and number > maximum:
                raise ValueError(f"STTWEB_{name} must be <= {maximum}, got {number}")
            return number

        def as_float(name: str, default: float, minimum: float | None = None) -> float:
            raw = value(name, str(default))
            try:
                number = float(raw)
            except ValueError:
                raise ValueError(f"STTWEB_{name} must be a number, got {raw!r}") from None
            if minimum is not None and number < minimum:
                raise ValueError(f"STTWEB_{name} must be >= {minimum}, got {number}")
            return number

        def as_choice(name: str, default: str, choices: set[str]) -> str:
            raw = value(name, default).lower()
            if raw not in choices:
                raise ValueError(f"STTWEB_{name} must be one of {sorted(choices)}, got {raw!r}")
            return raw

        backend = as_choice("BACKEND", "parakeet", VALID_BACKENDS)
        return cls(
            host=value("HOST", "127.0.0.1"),
            port=as_int("PORT", 8000, minimum=1, maximum=65535),
            backend=backend,
            model_id=value("MODEL", DEFAULT_WHISPER_MODEL if backend == "whisper" else DEFAULT_MODEL),
            device=as_choice("DEVICE", "auto", VALID_DEVICES),
            dtype=as_choice("DTYPE", "auto", VALID_DTYPES),
            username=value("USERNAME", "sttweb"),
            # intentionally not stripped: a password may contain spaces
            password=env.get("STTWEB_PASSWORD", ""),
            chunk_seconds=as_float("CHUNK_SECONDS", 300.0, minimum=1.0),
            leading_trim_seconds=as_float("LEADING_TRIM_SECONDS", 2.0, minimum=0.0),
            max_seconds=as_float("MAX_SECONDS", 3600.0, minimum=0.0),
            max_upload_mb=as_int("MAX_UPLOAD_MB", 200, minimum=1),
            log_level=value("LOG_LEVEL", "info").lower(),
        )