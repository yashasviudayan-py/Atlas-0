# Atlas-0 — Hugging Face Spaces entry point (Docker SDK).
#
# Mirrors docker/Dockerfile.web-vlm (the single-container web image with the
# bundled Ollama `moondream` VLM). HF Spaces only builds a Dockerfile at the
# repo root, hence this copy. Keep the two in sync; the deliberate differences
# for the Spaces free tier (CPU basic: 2 vCPU, 16 GB RAM) are:
#   - The runtime user has UID 1000 — Spaces runs containers as that UID, and
#     a mismatched owner breaks writes to /data and the baked model store.
#   - ATLAS_VLM_TIMEOUT_SECONDS defaults to 90 (slow CPU inference needs the
#     headroom); override it in the Space's Settings → Variables if needed.
#
# Space README metadata must declare `sdk: docker` and `app_port: 8420`.

# ── Stage 1: pull the vision model into a clean Ollama store ────────────────
FROM ollama/ollama:latest AS models

RUN ollama serve & \
    i=0; until ollama list >/dev/null 2>&1 || [ "$i" -ge 30 ]; do i=$((i + 1)); sleep 1; done \
    && ollama pull moondream

# CPU-only image: drop the GPU runner libraries (several GB we never load).
RUN rm -rf /usr/lib/ollama/cuda_* /usr/lib/ollama/rocm*

# ── Stage 2: Python app + Ollama runtime + baked model ──────────────────────
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/python \
    ATLAS_CONFIG=/app/configs/default.toml \
    ATLAS_API_HOST=0.0.0.0 \
    ATLAS_API_PORT=8420 \
    ATLAS_API_PUBLIC_DEMO=true \
    ATLAS_UPLOADS_WORKER_MODE=in_process \
    ATLAS_UPLOADS_STORAGE_DIR=/data/uploads \
    ATLAS_VLM_OLLAMA_HOST=http://127.0.0.1:11434 \
    ATLAS_VLM_TIMEOUT_SECONDS=90 \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_MODELS=/home/atlas/.ollama/models

WORKDIR /app

# libgl1/libglib2.0-0 satisfy native deps used by image/video processing.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Ollama server binary and its bundled runner libraries. The binary resolves
# llama-server relative to its own directory (../lib/ollama), so both must
# keep the source image's /usr/bin + /usr/lib/ollama layout.
COPY --from=models /usr/bin/ollama /usr/bin/ollama
COPY --from=models /usr/lib/ollama /usr/lib/ollama

# Install Python deps first for better layer caching. The `video` extra adds
# walkthrough (MP4/MOV/WEBM) ingestion via PyAV (ffmpeg ships in the wheel).
COPY pyproject.toml .
COPY python/ python/
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[video]"

# Runtime assets used by the API, sample report, and static app.
COPY configs/ configs/
COPY data/sample_walkthrough/ data/sample_walkthrough/
COPY data/eval_corpus/ data/eval_corpus/
COPY frontend/ frontend/
COPY docker/entrypoint-web-vlm.sh /usr/local/bin/entrypoint-web-vlm.sh

RUN useradd --create-home --uid 1000 atlas \
    && chmod +x /usr/local/bin/entrypoint-web-vlm.sh \
    && mkdir -p /data/uploads /data/objects \
    && chown -R atlas:atlas /app /data

# Baked model store (moondream) owned by the runtime user.
COPY --from=models --chown=atlas:atlas /root/.ollama /home/atlas/.ollama

USER atlas

EXPOSE 8420
VOLUME ["/data"]

# Liveness probe: GET /health must return 200. Resolve the port the same way
# the entrypoint does ($PORT on Render/Railway/Fly, else 8420).
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT','8420'))"

CMD ["/usr/local/bin/entrypoint-web-vlm.sh"]
