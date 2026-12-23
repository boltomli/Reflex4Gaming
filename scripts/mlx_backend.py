"""MLX backend for the Reflex4Gaming daemon/runner.

Replaces the GGUF + llama.cpp ``cpp_vision_t serve`` child process with the
local APUS-Reflex4-MLX-4bit model (runtime/mlx_runtime.py). The repo's Python
layers (DecisionRuntime, session memory, HTTP daemon, game client) stay as-is.

The model directory is ``APUS_REFLEX4_ROOT`` (default: ./APUS-Reflex4-MLX-4bit
next to the repo root) and must contain runtime/, examples/, runtime/apus.safetensors,
runtime/readout.safetensors, runtime/vision/ — i.e. the official MLX snapshot.

No prefix state snapshot: the MLX runtime has no serialisable KV state, so the
daemon must run with --no-prefix-cache (apus_daemon_mlx.py injects it).
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

WIDTH = 2048


def mlx_model_root(repo_root: Path) -> Path:
    import os

    env = os.environ.get("APUS_REFLEX4_ROOT")
    root = Path(env).expanduser().resolve() if env else (repo_root / "APUS-Reflex4-MLX-4bit").resolve()
    runtime = root / "runtime"
    if not (runtime / "mlx_runtime.py").is_file():
        raise RuntimeError(
            f"APUS_REFLEX4_ROOT={root} is not an APUS-Reflex4 MLX snapshot (missing runtime/mlx_runtime.py). "
            "Point APUS_REFLEX4_ROOT at the local MLX model directory."
        )
    return root


class MlxServer:
    """Minimal stand-in for HiddenServer backed by mlx_runtime.hidden_states."""

    def __init__(self, upstream: Path, n_ctx: int = 4096):
        self.upstream = Path(upstream).resolve()
        self.runtime = self.upstream / "runtime"
        if str(self.runtime) not in sys.path:
            sys.path.insert(0, str(self.runtime))
        import mlx.core as mx  # noqa: F401
        import mlx_runtime

        self.mlx_runtime = mlx_runtime
        self.projections = self.runtime / "apus.safetensors"
        if not self.projections.is_file():
            raise RuntimeError(f"Missing projections: {self.projections}")
        self.n_ctx = int(n_ctx)
        self.last_ms = 0.0
        self.align = 128
        self.mmproj = None
        self.vision_gpu = False
        self.exe = Path("mlx")
        self.gguf = Path(self.upstream.name)
        self.threads = 0
        self.lock = threading.RLock()

    # -- core forward ------------------------------------------------------
    def forward(self, token_ids, *, pixel_values=None, image_grid_thw=None) -> np.ndarray:
        t0 = time.perf_counter()
        rows = self.mlx_runtime.hidden_states(
            self.upstream,
            self.projections,
            [int(x) for x in token_ids],
            paged=True,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(rows, dtype=np.float32)

    def hidden(self, token_ids) -> np.ndarray:
        return self.forward(token_ids)

    # -- interface used by apus_daemon / apus_fast -------------------------
    def free(self, slot: int) -> None:  # no server-side snapshots in MLX mode
        return None

    def close(self, timeout: float = 0.0) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def make_mlx_hidden_server(upstream: Path):
    """Return a HiddenServer-compatible class bound to ``upstream``."""

    class _Server(MlxServer):
        def __init__(self, *args, n_ctx: int = 4096, **kwargs):
            # HiddenServer(exe, gguf, threads=..., log=..., n_ctx=..., mmproj=..., vision_gpu=...)
            super().__init__(upstream, n_ctx=n_ctx)

    return _Server


def make_mlx_forward(server, threads: int = 0, mmproj=None):
    def forward(token_ids, *, pixel_values=None, image_grid_thw=None):
        return server.forward(token_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw)

    return forward


def install(af) -> Path:
    """Patch an imported ``apus_fast`` module to use the MLX backend."""
    repo_root = Path(__file__).resolve().parent.parent
    upstream = mlx_model_root(repo_root)
    af.UPSTREAM = upstream
    af.RUNTIME = upstream / "runtime"
    af.EXAMPLES = upstream / "examples"
    af.PROJECTIONS = af.RUNTIME / "apus.safetensors"
    af.DEFAULT_GGUF = Path(upstream.name)
    af.DEFAULT_MMPROJ = None
    af.DEFAULT_EXE = Path("mlx-backend")
    af.DEFAULT_VULKAN_EXE = Path("mlx-backend")
    af.DEFAULT_CUDA_EXE = Path("mlx-backend")
    af.HiddenServer = make_mlx_hidden_server(upstream)
    af.make_forward = make_mlx_forward
    af.default_exe = lambda **kwargs: Path("mlx-backend")
    af.vision_backend = lambda exe: "mlx"
    af.is_gpu_exe = lambda exe: False
    af.is_vulkan_exe = lambda exe: False
    af.is_cuda_exe = lambda exe: False
    return upstream
