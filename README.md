# sttweb

A small web app for speech-to-text transcription, powered by NVIDIA's
[Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) model
by default, or optionally by [OpenAI Whisper](https://huggingface.co/openai/whisper-small)
(`STTWEB_BACKEND=whisper`), using Hugging Face Transformers.

**Features**

- Record microphone audio in the browser **or** upload an audio file
  (mp3, m4a, wav, ogg, webm/opus, … — anything ffmpeg can decode)
- Automatic language detection with Parakeet (25 European languages), punctuation
  and capitalization included; leading music/silence is detected and trimmed
  before transcribing so intros do not confuse language detection
- German/English user interface (German by default; toggle button in the top
  right) — with Whisper, the selected UI language (de/en) is enforced for the
  transcription; with Parakeet, only the UI is translated and speech auto-detects
- **Word-level timestamps**: click any word in the transcript to jump to that
  point in the audio; the currently spoken word is highlighted during playback
- Editable transcript + copy-to-clipboard
- Long recordings are transcribed in chunks (keeps memory bounded on a 16 GB GPU)
- Optional password protection (HTTP Basic auth) for public deployment
- Audio is never stored server-side — playback uses the browser's local copy of
  the file/recording
- The model is pre-loaded in the background at startup; `/api/health` reports
  when it is ready
- Docker image + compose file with NVIDIA GPU support; runs comfortably on a
  T4 (16 GB VRAM, ~2–4 GB used in fp16)

## Requirements

- **GPU server:** NVIDIA driver ≥ 525 (CUDA 12), Docker +
  [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  The Docker image pins a CUDA 12.x torch build for this reason — the default
  PyPI torch (2.16+) is built against CUDA 13 and would require driver ≥ 580.
- **Local (without Docker):** Python ≥ 3.11, `ffmpeg` on PATH, and an NVIDIA
  driver matching the torch build you install (CUDA 12.x wheels: ≥ 525; the
  current default CUDA 13 wheels: ≥ 580 — see GPU notes). CPU-only inference
  also works for short clips.

## Quick start (Docker, recommended)

```bash
cp .env.example .env        # then edit .env and set STTWEB_PASSWORD!
docker compose up -d --build
docker compose logs -f      # first start downloads the model (~2.4 GB, cached in a volume)
```

Open <http://localhost:8000> (the compose file publishes the port on localhost
only; Apache on the same host proxies to it — see below).

> **Note:** the first startup downloads the model from Hugging Face. The server
> answers `/api/health` immediately (`"model_loaded": false` while the model is
> still warming up), and the first transcription request waits until loading
> finished. The model is cached in the `hf-cache` Docker volume, so
> rebuilds/restarts do not re-download it.

### Change the published (host) port

There are two ports involved:

- **Inside the container:** the app listens on port `8000` (`STTWEB_PORT`,
  set in the Dockerfile). There is usually no reason to change it.
- **Outside the container (what matters for Apache):** the port the container
  publishes on the host. Configure it in `.env`:

```bash
STTWEB_HOST_PORT=9000        # default: 8000
```

Then recreate the container — `docker compose up -d` detects the changed
configuration and recreates it automatically:

```bash
docker compose up -d         # or, if you use the systemd unit: systemctl restart sttweb
```

If you changed the port, update the `ProxyPass`/`ProxyPassReverse` targets in
your Apache config accordingly (see below).

By default the port is published on `127.0.0.1` only. To expose it on all
interfaces (e.g. when Apache runs on a *different* machine), edit the `ports:`
entry in `docker-compose.yml` to `"8000:8000"` and restrict access with a
firewall.

### Auto-start at boot with systemd

The `sttweb.service` file (repo root) runs the compose stack as a systemd
service. Put the project where it should live (e.g. `/opt/sttweb`, including
your `.env`) and install the unit:

```bash
cd /opt/sttweb                 # project directory (docker-compose.yml + .env)
docker compose build           # optional — the first start builds the image anyway

sudo cp sttweb.service /etc/systemd/system/
# edit WorkingDirectory= in the unit if you used a different path
sudo systemctl daemon-reload
sudo systemctl enable --now sttweb
```

Manage it like any other service:

```bash
systemctl status sttweb
systemctl restart sttweb
journalctl -u sttweb -f        # service log (start/stop actions)
docker compose logs -f         # container log (run from the project directory)
```

Details:

- The unit starts the container after `docker.service` and the network are up;
  `systemctl stop sttweb` runs `docker compose down` — the model cache volume
  survives.
- `TimeoutStartSec=0`: the first start can take minutes while the image is
  built.
- Crashes *between* service actions are handled by the container's
  `restart: unless-stopped` policy; even without systemd, the container then
  comes back when the Docker daemon starts.
- The unit assumes the Compose v2 plugin (`docker compose`). If your system
  only has the legacy `docker-compose` binary, adjust the two `Exec` lines.
- It runs as root (the default). If you prefer a dedicated user, add it to the
  `docker` group and set `User=` in the unit.

## Quick start (local Python, with [uv](https://docs.astral.sh/uv/))

```bash
# install uv, if you don't have it yet:
curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv                              # creates .venv (uses Python >= 3.11, or fetches one)
# GPU driver in the CUDA 12 family (>= 525, e.g. 535)? Install the CUDA 12
# torch build FIRST — `uv pip install -e .` then keeps it:
# uv pip install torch==2.13.0+cu129 --index-url https://download.pytorch.org/whl/cu129
uv pip install -e .                  # default torch is a CUDA 13 build (needs driver >= 580)
# CPU-only torch (smaller download):
# uv pip install torch --index-url https://download.pytorch.org/whl/cpu

sudo apt install ffmpeg              # required for decoding uploaded audio

source .venv/bin/activate
STTWEB_PASSWORD=change-me ./run.sh r # or: python -m sttweb --port 8000
```

Then open <http://127.0.0.1:8000>. After the install the `sttweb` console
script is available as well.

> **Note:** this project is installed with `uv pip` (the classic pip-compatible
> interface) on purpose. Avoid `uv run`/`uv sync` for the CPU-only torch setup:
> their environment sync would resolve torch from PyPI and replace the `+cpu`
> build with the multi-GB CUDA wheels.

`./run.sh` helpers: `r` = run server, `t` = run tests, `d` = docker compose up.

## Apache reverse proxy

Enable the proxy modules once:

```bash
a2enmod proxy proxy_http headers ssl
```

**Whole virtual host** (e.g. `https://stt.example.com`):

```apache
<VirtualHost *:443>
    ServerName stt.example.com
    # ... your SSL configuration ...

    ProxyPreserveHost On
    # Long recordings can take longer than real time to transcribe; a too-short
    # proxy timeout aborts the browser request while the server keeps working.
    # retry=0 avoids re-submitting a timed-out POST and duplicating GPU work.
    ProxyPass        / http://127.0.0.1:8000/ retry=0 timeout=3600
    ProxyPassReverse / http://127.0.0.1:8000/

    # Keep this >= ProxyPass timeout and >= STTWEB_MAX_SECONDS:
    ProxyTimeout 3600
    # If you globally limit request bodies, raise it for this vhost:
    LimitRequestBody 0
</VirtualHost>
```

**Under a sub-path** (e.g. `https://example.com/sttweb/`):

```apache
    ProxyPass        /sttweb/ http://127.0.0.1:8000/ retry=0 timeout=3600
    ProxyPassReverse /sttweb/ http://127.0.0.1:8000/
```

The web UI uses relative URLs, so no app configuration is needed — but keep
these points in mind:

- **The trailing slash on both sides matters.** `ProxyPass /sttweb/
  http://127.0.0.1:8000/` *strips* the prefix: the app never sees `/sttweb`.
  Do **not** write `ProxyPass /sttweb http://127.0.0.1:8000/sttweb` — the app
  has no knowledge of the prefix (no root-path handling), so every request
  would 404.
- **Use the trailing-slash URL** `https://example.com/sttweb/`. A request to
  `/sttweb` (no slash) does **not** match `ProxyPass /sttweb/` — Apache serves
  it from the DocumentRoot and returns its *own* 404 page (the request never
  reaches the app). To make the slash-less URL work as well, add:
  `RedirectMatch "^/sttweb$" "/sttweb/"` (mod_alias) to the virtual host.
- **Rule order:** if the vhost has other `ProxyPass` rules (e.g. a catch-all
  `ProxyPass /`), the `/sttweb/` rule must come *first* — Apache evaluates
  them in order.
- The health endpoint is then at `https://example.com/sttweb/api/health`
  (unauthenticated, same as at the root).
- No WebSocket configuration is needed — the app uses plain HTTP only.
- Minor: the built-in API docs (`/sttweb/docs`) cannot load their OpenAPI
  schema under a sub-path (FastAPI generates absolute URLs there). The app
  itself is unaffected; use the HTTP API section (curl) instead.

The proxy target `http://127.0.0.1:8000` assumes the default published port;
if you changed `STTWEB_HOST_PORT` (see Docker quick start), use that port
instead.

**HTTPS is required for microphone recording** (browsers only allow
`getUserMedia` in secure contexts; `http://localhost` is exempt). File upload
also works over plain HTTP.

The app handles authentication itself (Basic auth dialog in the browser), so no
Apache auth configuration is needed. `/api/health` is intentionally not
protected (for monitoring/health checks).

## Configuration (environment variables)

| Variable              | Default                      | Meaning                                            |
|-----------------------|------------------------------|----------------------------------------------------|
| `STTWEB_HOST`         | `127.0.0.1`                  | Bind address (Dockerfile sets `0.0.0.0`)           |
| `STTWEB_PORT`         | `8000`                       | Bind port                                          |
| `STTWEB_BACKEND`      | `parakeet`                   | `parakeet` (auto-detect language) or `whisper` (enforce UI language de/en) |
| `STTWEB_MODEL`        | `nvidia/parakeet-tdt-0.6b-v3` / `openai/whisper-small` | Hugging Face model id (default depends on `STTWEB_BACKEND`) |
| `STTWEB_DEVICE`       | `auto`                       | `auto`, `cpu` or `cuda`                            |
| `STTWEB_DTYPE`        | `auto`                       | `auto` (fp16/bf16 on GPU, fp32 on CPU), `fp16`, `bf16`, `fp32` |
| `STTWEB_PASSWORD`     | *(empty)*                    | Password for Basic auth; **empty disables auth**   |
| `STTWEB_USERNAME`     | `sttweb`                     | Username for Basic auth                            |
| `STTWEB_CHUNK_SECONDS`| `300`                        | Long audio is split into chunks of this length     |
| `STTWEB_LEADING_TRIM_SECONDS` | `2`                   | If the first detected word starts later than this, trim the leading non-speech and transcribe again (`0` = disable) |
| `STTWEB_MAX_SECONDS`  | `3600`                       | Reject audio longer than this (`0` = unlimited)    |
| `STTWEB_MAX_UPLOAD_MB`| `200`                        | Reject uploads larger than this                    |
| `STTWEB_LOG_LEVEL`    | `info`                       | `debug`, `info`, `warning`, …                      |
| `STTWEB_HOST_PORT`\*  | `8000`                       | Host port published by docker compose (see Docker quick start) |
| `HF_HOME`             | `~/.cache/huggingface`       | Where the model is downloaded to                   |

\* Read by Docker Compose from `.env`, not by the app itself — the app always
listens on `STTWEB_PORT` inside the container.

Command line: `python -m sttweb [--host H] [--port P]` (overrides env vars).

### Whisper backend

Set `STTWEB_BACKEND=whisper` (in `.env` for Docker, or in the environment for
local Python) to use Whisper instead of Parakeet:

```bash
STTWEB_BACKEND=whisper
# optional: choose a different Whisper checkpoint (default: openai/whisper-small)
STTWEB_MODEL=openai/whisper-large-v3
```

- The default checkpoint is `openai/whisper-small` (~500 MB in fp16, ~6x faster
  than `large-v3` with good German/English accuracy and forced-language support).
  For maximum accuracy, set `STTWEB_MODEL=openai/whisper-medium` (~2.5 GB) or
  `STTWEB_MODEL=openai/whisper-large-v3` (~3 GB) — both fit comfortably on a
  16 GB GPU in fp16, but are considerably slower on long recordings.
- **The language selected in the web UI (`de`/`en`) is enforced** for every
  transcription: the frontend sends `?language=de` or `?language=en` with each
  request, and Whisper is called with that language forced (no auto-detection).
  If the parameter is omitted, `de` (the UI's default) is used. Switching the
  UI language and clicking „Erneut transkribieren“ / “Transcribe again”
  re-transcribes with the new language. `/api/health` reports
  `"backend": "whisper"` and the UI shows which language is enforced.
- Word-level timestamps are produced by Whisper's alignment heads, so clicking
  words and word highlighting work the same way as with Parakeet. Long audio
  uses Whisper's built-in long-form generation (`STTWEB_CHUNK_SECONDS` and
  `STTWEB_LEADING_TRIM_SECONDS` only apply to Parakeet). Progress (percentage,
  elapsed time, ETA) is logged server-side roughly every 30 s — follow with
  `docker compose logs -f`.

## GPU notes (T4, 16 GB VRAM)

- The model (~0.6 B parameters) uses fp16 on a T4 (bf16 requires Ampere+),
  occupying roughly 2–4 GB including activations — plenty of headroom.
- Attention is O(n²) in the encoded audio length, so long files are processed
  in `STTWEB_CHUNK_SECONDS`-sized chunks (default 5 minutes). If you have
  enough VRAM headroom you can raise it (e.g. `600`) for fewer chunk
  boundaries; lower it if you ever see OOM errors.
- Measured: a 7.4 s clip transcribed in ~1 s on a 12-core CPU (fp32) after
  model load. CPU cost grows quadratically with audio length, so use the GPU
  for long recordings.
- Transcriptions are serialized (one at a time) — appropriate for a single
  user / small team. Run a single uvicorn worker (the default); do not scale
  with `--workers` unless each worker gets its own GPU memory budget.
- **Driver vs. torch CUDA version:** the default PyPI torch (2.16+) is built
  against CUDA 13 and needs host driver ≥ 580. On older drivers (e.g. 535 /
  CUDA 12.2) it logs *"CUDA initialization: The NVIDIA driver on your system
  is too old"* and the app falls back to CPU (`STTWEB_DEVICE=auto`). The
  Docker image pins `torch==2.13.0+cu129` (newest CUDA 12.x build), which runs
  on the whole CUDA 12 driver family (≥ 525) — or update the host driver to
  ≥ 580 and drop the pin. Verify with `/api/health` (`"device": "cuda"`).

## HTTP API

- `GET /api/health` → `{"status": "ok", "model_loaded": bool, "device": str, "model_id": str, "backend": str}`
- `POST /api/transcribe` — body: raw audio bytes (any ffmpeg-decodable format);
  optional query parameter `?language=de|en` (forced by Whisper, defaults to
  `de`; ignored by Parakeet)
  → `{"text": str, "words": [{"word": str, "start": float, "end": float}, ...], "duration": float}`
  (timestamps in seconds, relative to the start of the audio)
- Requests are queued and executed one at a time (single GPU); while the model
  is still loading, the first request waits for the load to finish.

## Development

```bash
uv pip install -e ".[dev]"
source .venv/bin/activate
./run.sh t        # pytest (audio-decoding tests are skipped if ffmpeg is absent)
```

Tests use a fake transcriber, so no model/GPU is needed.

Project layout:

```
sttweb/
  config.py       # environment-based settings
  audio.py        # ffmpeg decoding (-> 16 kHz mono float32) + chunking
  transcribe.py   # Parakeet/Whisper model wrappers, token -> word timestamps
  server.py       # FastAPI app: auth, API, static UI
  cli/main.py     # `python -m sttweb` entry point
  static/         # web UI (index.html, app.js, style.css)
```

## Troubleshooting

- **"ffmpeg was not found"** — install ffmpeg on the host (or use the Docker
  image, which bundles it).
- **`torch.cuda.is_available()` is False in Docker** — check that the
  [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  is installed and that `docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi`
  works. The image pins a CUDA 12 torch build (driver ≥ 525); a default PyPI
  torch install (CUDA 13) would need driver ≥ 580.
- **"CUDA initialization: The NVIDIA driver on your system is too old (found
  version 12020)"** at container start — the installed torch is a CUDA 13
  build (needs driver ≥ 580) but the host driver only supports CUDA 12.2
  (535.x). The app keeps working on CPU. Fix: rebuild with the current
  Dockerfile (`docker compose build && docker compose up -d`; it pins
  `torch==2.13.0+cu129`, which works with driver ≥ 525), or update the host
  NVIDIA driver to ≥ 580. Check `/api/health` afterwards — `"device"` should
  read `cuda`.
- **Wrong language or garbled transcript on audio with a music/silence intro**
  — the app first locates the first spoken word with the same model and, if it
  starts after `STTWEB_LEADING_TRIM_SECONDS` (default `2`), trims the leading
  part and transcribes again (timestamps still refer to the original audio).
  Raise this value for longer intros, or set it to `0` to disable trimming.
- **Browser login dialog repeats after wrong password** — clear stored
  credentials for the site (browser-specific).
- **413 from Apache on large uploads** — raise `LimitRequestBody` for the
  virtual host (see proxy config above).
- **404 for `https://host/sttweb` (no trailing slash), but the app works for
  `https://host/sttweb/`** — `ProxyPass /sttweb/` only matches paths that
  *start with* `/sttweb/`; the slash-less URL falls through to the
  DocumentRoot. Use the slash version, or add the `RedirectMatch` shown in
  the Apache section.
- **"Transcription failed: HTTP 504" (or an empty message) on long files while
  the GPU is still busy** — Apache's proxy timed out waiting for the response
  (`ProxyPass ... timeout=...` / `ProxyTimeout`, often 600/900 s) and returned
  504; the server keeps transcribing in the background. Raise the proxy
  timeouts (e.g. `3600`, see Apache section) and set `retry=0` so a timed-out
  POST is not re-submitted. Follow progress in `docker compose logs -f` —
  Whisper logs its percentage, elapsed time and ETA roughly every 30 s.