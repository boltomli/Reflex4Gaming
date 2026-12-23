#!/usr/bin/env python3
"""MLX-backed drop-in for scripts/apus_fast.py.

Uses the local APUS-Reflex4-MLX-4bit snapshot (APUS_REFLEX4_ROOT or
./APUS-Reflex4-MLX-4bit) instead of the GGUF + llama.cpp serve process:

  .apus-env/venv/bin/python scripts/apus_fast_mlx.py decide \
      --input APUS-Reflex4-MLX-4bit/examples/smoke.jsonl --depth 1 --timing
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("APUS_REFLEX4_ROOT", str(ROOT / "APUS-Reflex4-MLX-4bit"))

import mlx_backend  # noqa: E402
import apus_fast as af  # noqa: E402

mlx_backend.install(af)

if __name__ == "__main__":
    raise SystemExit(af.main())
