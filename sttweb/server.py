"""FastAPI application: static web UI + JSON transcription API.

Endpoints:
    GET  /api/health      - liveness/readiness probe (never requires auth)
    POST /api/transcribe  - raw audio bytes in, JSON {text, words, duration} out
    /                    - the web UI (static files)

Authentication: if ``STTWEB_PASSWORD`` is set, every endpoint except
``/api/health`` requires HTTP Basic auth (username ``STTWEB_USERNAME``,
default "sttweb"). The browser then shows its native login dialog.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .audio import AudioError, decode_audio, duration_seconds
from .config import Settings, VALID_LANGUAGES
from .transcribe import make_transcriber

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

AUTH_REALM = "sttweb"


def _check_basic_auth(header: str | None, settings: Settings) -> bool:
    """Validate an ``Authorization: Basic ...`` header against the settings."""
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(header[6:].strip(), validate=True).decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return False
    username, _, password = decoded.partition(":")
    return (
        secrets.compare_digest(username, settings.username)
        and secrets.compare_digest(password, settings.password)
    )


def create_app(settings: Settings | None = None, transcriber: object | None = None) -> FastAPI:
    """Build the app. ``transcriber`` may be injected (e.g. a fake for tests)."""
    settings = settings or Settings.from_env()
    if transcriber is None:
        transcriber = make_transcriber(settings)

    # Serializes GPU work: one transcription at a time.
    gpu_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Warm the model up in the background so the server accepts requests
        # immediately; failures are logged and retried on the first request.
        async def warmup() -> None:
            try:
                await run_in_threadpool(transcriber.load)
                logger.info("Model pre-loaded.")
            except Exception:
                logger.exception(
                    "Model pre-loading failed; it will be retried on the first transcription request."
                )

        task = asyncio.create_task(warmup())
        app.state.warmup_task = task
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(
        title="sttweb",
        description="Speech-to-text transcription with Parakeet TDT or Whisper",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.transcriber = transcriber

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        if settings.auth_enabled and request.url.path != "/api/health":
            if not _check_basic_auth(request.headers.get("authorization"), settings):
                return JSONResponse(
                    {"detail": "authentication required"},
                    status_code=401,
                    headers={"WWW-Authenticate": f'Basic realm="{AUTH_REALM}"'},
                )
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            # Always revalidate the UI assets so a browser never keeps running
            # an old app.js (e.g. one that does not send ?language=...).
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "model_loaded": bool(getattr(transcriber, "model_loaded", False)),
            "device": getattr(transcriber, "device", None) or "unknown",
            "model_id": settings.model_id,
            "backend": settings.backend,
        }

    @app.post("/api/transcribe")
    async def transcribe(request: Request) -> JSONResponse:
        # Default to "de" (the UI's default language) so older frontends and
        # direct API callers also work; the UI always sends its selected language.
        language = (request.query_params.get("language") or "").strip().lower() or "de"
        if language not in VALID_LANGUAGES:
            return JSONResponse(
                {"detail": f"unsupported language {language!r}; "
                           f"must be one of {sorted(VALID_LANGUAGES)}"},
                status_code=400,
            )

        # Read the raw body with a size cap (the frontend sends the audio
        # file/recording as the raw request body).
        max_bytes = settings.max_upload_mb * 1024 * 1024
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > max_bytes:
                return JSONResponse(
                    {"detail": f"upload exceeds the {settings.max_upload_mb} MB limit"},
                    status_code=413,
                )
        if not body:
            return JSONResponse({"detail": "empty upload"}, status_code=400)

        try:
            audio = await run_in_threadpool(decode_audio, bytes(body))
        except AudioError as exc:
            return JSONResponse({"detail": f"could not decode audio: {exc}"}, status_code=400)

        seconds = duration_seconds(audio)
        if settings.max_seconds > 0 and seconds > settings.max_seconds:
            return JSONResponse(
                {"detail": f"audio is {seconds:.0f} s long, limit is {settings.max_seconds:.0f} s "
                           "(configure via STTWEB_MAX_SECONDS)"},
                status_code=400,
            )

        logger.info("Transcribing %0.1f s of audio ...", seconds)
        async with gpu_lock:
            try:
                if settings.is_whisper:
                    result = await run_in_threadpool(transcriber.transcribe, audio, language=language)
                else:
                    result = await run_in_threadpool(transcriber.transcribe, audio)
            except Exception:
                logger.exception("Transcription failed")
                return JSONResponse(
                    {"detail": "transcription failed, see server log for details"},
                    status_code=500,
                )

        logger.info("Done: %d words.", len(result.words))
        return JSONResponse({
            "text": result.text,
            "words": [
                {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3)}
                for w in result.words
            ],
            "duration": round(result.duration, 3),
        })

    # Static web UI (mounted last so the API routes take precedence).
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app