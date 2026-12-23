FROM python:3.12-slim-bookworm

# ffmpeg decodes uploaded/recorded audio files (mp3, m4a, webm/opus, ...).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY sttweb ./sttweb
# Plain `pip install torch` pulls the CUDA 12 wheels, which work on the T4
# when the container runtime is started with GPU access (nvidia-container-toolkit).
RUN pip install --no-cache-dir .

# Bind to all interfaces inside the container; the port is published by compose.
ENV STTWEB_HOST=0.0.0.0 \
    STTWEB_PORT=8000 \
    HF_HOME=/data/hf

# The Hugging Face model cache lives here; mount a volume so the ~2.4 GB
# model is only downloaded once (see docker-compose.yml).
RUN mkdir -p /data/hf

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4); sys.exit(0 if r.status==200 else 1)"

CMD ["python", "-m", "sttweb"]