#!/usr/bin/env bash
# APUS-Reflex4-MLX-4bit launcher.
# 1) Removes macOS AppleDouble "._*" files (created on exFAT) that break
#    transformers' Python module scan inside the venv.
# 2) Points the runtime at the project-local env and forwards all args to
#    APUS-Reflex4-MLX-4bit/quickstart.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL="$ROOT/APUS-Reflex4-MLX-4bit"
ENV_HOME="$ROOT/.apus-env"

if [[ ! -d "$MODEL" ]]; then
  echo "run-apus: missing model directory: $MODEL" >&2
  exit 2
fi

# Clean before every launch (cheap: only metadata junk, not model weights).
find "$ENV_HOME" "$MODEL" \( -name '._*' -type f -o -name '.DS_Store' -type f \) -delete 2>/dev/null || true

export APUS_ENV_HOME="$ENV_HOME"
cd "$MODEL"
exec bash quickstart.sh "$@"
