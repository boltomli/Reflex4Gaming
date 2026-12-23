#!/usr/bin/env bash
# Reflex4Gaming MLX daemon launcher (local APUS-Reflex4-MLX-4bit, no GGUF).
# 1) Removes macOS AppleDouble "._*" files (created on exFAT) that break
#    transformers' Python module scan inside the venv.
# 2) Starts scripts/apus_daemon_mlx.py with the project-local venv; any extra
#    args (e.g. --port 8765 --depth 3 --vision-frames 6) are forwarded as-is.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL="$ROOT/APUS-Reflex4-MLX-4bit"
ENV_HOME="$ROOT/.apus-env"
PY="$ENV_HOME/venv/bin/python"

if [[ ! -x "$PY" ]]; then
  echo "run-reflex4-mlx: missing python: $PY" >&2
  exit 2
fi
if [[ ! -d "$MODEL" ]]; then
  echo "run-reflex4-mlx: missing model directory: $MODEL" >&2
  exit 2
fi

find "$ENV_HOME" "$MODEL" \( -name '._*' -type f -o -name '.DS_Store' -type f \) -delete 2>/dev/null || true

export PYTHONDONTWRITEBYTECODE=1
export APUS_REFLEX4_ROOT="$MODEL"
cd "$ROOT"
exec "$PY" scripts/apus_daemon_mlx.py "$@"
