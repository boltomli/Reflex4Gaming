#!/usr/bin/env python3
"""MLX-backed HTTP decision daemon (same API as scripts/apus_daemon.py).

Uses the local APUS-Reflex4-MLX-4bit snapshot (APUS_REFLEX4_ROOT or
./APUS-Reflex4-MLX-4bit). Prefix state snapshots are disabled automatically:
the MLX runtime does not expose serialisable KV/state restore.

  .apus-env/venv/bin/python scripts/apus_daemon_mlx.py --port 8765 --depth 3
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

import apus_daemon as daemon  # noqa: E402


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--prefix-cache" not in argv and "--no-prefix-cache" not in argv:
        argv.append("--no-prefix-cache")
    return daemon.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
