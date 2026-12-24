# AGENTS.md

"sttweb": FastAPI backend + vanilla-JS frontend that transcribes uploaded/recorded audio
with NVIDIA Parakeet TDT 0.6B v3 (HF Transformers) and returns word-level timestamps.
README.md is the authoritative doc for config env vars, Docker/Apache deployment, and
troubleshooting — don't duplicate it here.

## Commands

- Tests: `.venv/bin/python -m pytest -q` (single: `... tests/test_server.py -q` or `-k name`).
  No model/GPU/network needed — tests inject a `FakeTranscriber` via
  `create_app(settings, transcriber=...)`.
- 3 audio tests are silently **skipped** without ffmpeg on PATH (it lives in
  `~/.local/bin`, not the default PATH). For full runs:
  `export PATH="$HOME/.local/bin:$PATH"` first.
- Run server: `STTWEB_PASSWORD=change-me .venv/bin/python -m sttweb --port 8000`
  (CLI has only `--host`/`--port`; everything else is `STTWEB_*` env vars, see `sttweb/config.py`).
- `./run.sh r|t|d` exists but calls bare `python3`/`pytest`/`docker` — needs an activated venv;
  `d` (docker) does not work on this machine.
- No linter/formatter/typechecker configured — pytest only.

## Environment quirks (this dev machine)

- No GPU, no docker, no systemd. `STTWEB_DEVICE=auto` falls back to CPU here.
- `.venv` = Python 3.13, torch 2.16.0+cpu, transformers 5.27.1 — CPU-only **on purpose**;
  don't recreate or "upgrade" it casually.
- The Parakeet model (~2.4 GB) is cached in `~/.cache/huggingface`, so real-model checks are
  possible: start the server, POST audio to `/api/transcribe` with Basic auth (~1 s for 7.4 s
  audio on CPU). Unit tests never load the real model.

## Gotchas & constraints

- **uv**: use `uv venv` + `uv pip install` only. **Never `uv run`/`uv sync`** — their env sync
  re-resolves torch from PyPI and replaces the `+cpu` build with multi-GB CUDA wheels (verified
  with a dry-run). There is intentionally no `uv.lock`.
- **Dockerfile pins `torch==2.13.0+cu129`** (from the cu129 index) on purpose: default PyPI
  torch (2.16+) is a CUDA 13 build requiring driver ≥ 580, while the deployment server has
  535.x (CUDA 12.2). Don't remove/update the pin without checking driver requirements. The
  subsequent `pip install .` keeps it (satisfies `torch>=2.4`).
- **transcribe.py uses the transformers 5.x TDT API** (verified against the real model): lazy
  `AutoModelForTDT`/`AutoProcessor` → `processor(audio, sampling_rate=16000)` →
  `model.generate(input_features=..., attention_mask=..., return_dict_in_generate=True)` →
  `processor.decode(sequences, durations=output.durations, ...)`, then `tokens_to_words()`
  groups subword tokens into words. `max_new_tokens = int(duration*12)+256` is deliberate
  (the default 930-token cap truncates long chunks). Don't "simplify" to older API shapes.
- **`STTWEB_BACKEND=whisper`** switches to `WhisperTranscriber` (HF `AutoModelForSpeechSeq2Seq` + ASR pipeline with `return_timestamps="word"` for word-level timestamps and Whisper's own long-form generation). The frontend sends `?language=de|en` on every `/api/transcribe` call; Whisper forces that language (no auto-detection, defaults to `de` when omitted), while Parakeet ignores it.
- **Frontend must stay relative-URL-only** (`ROOT = location.pathname.replace(/[^/]*$/, "")`
  in app.js; `href="style.css"` in index.html): the app is deployed behind Apache under the
  sub-path `/sttweb/`, and `ProxyPass /sttweb/ ... /` strips the prefix — the app has no
  root-path handling. Audio stays browser-side (Blob + object URL); don't add server-side
  audio storage.
- `STTWEB_HOST_PORT` appears nowhere in `sttweb/` — it is read by docker-compose from `.env`
  only; the app always listens on `STTWEB_PORT` (8000) inside the container.
- `/api/health` may report `"model_loaded": false` briefly after startup while background
  warmup runs — documented behavior, not a bug. Transcriptions are serialized via an
  asyncio lock (single GPU); long audio is chunked at `STTWEB_CHUNK_SECONDS` (default 300).

## Git

- Work happens on `main`; remote `origin` = github.com/Bluemi/sttweb; git identity is set
  repo-locally (Bruno Schilling). Commit when asked; do not push unless asked.
