#!/bin/sh
# Entrypoint for the web+VLM single-container image: starts the local Ollama
# server, waits until it answers, then runs the API in the foreground.
#
# If Ollama fails to come up the API still starts — analysis degrades to the
# heuristic fallback and /health reports the degraded-provider warning, which
# is strictly better than a container that never becomes healthy.
set -eu

export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

ollama serve &

i=0
until ollama list >/dev/null 2>&1; do
  i=$((i + 1))
  if [ "$i" -ge 60 ]; then
    echo "WARN: Ollama did not become ready in 60s; starting API in degraded mode." >&2
    break
  fi
  sleep 1
done

exec uvicorn atlas.api.server:app --host 0.0.0.0 --port "${PORT:-8420}"
