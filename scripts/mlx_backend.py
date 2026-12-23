"""MLX backend for the Reflex4Gaming daemon/runner.

Replaces the GGUF + llama.cpp ``cpp_vision_t serve`` child process with the
local APUS-Reflex4-MLX-4bit model (runtime/mlx_runtime.py). The repo's Python
layers (DecisionRuntime, session memory, HTTP daemon, game client) stay as-is.

The model directory is ``APUS_REFLEX4_ROOT`` (default: ./APUS-Reflex4-MLX-4bit
next to the repo root) and must contain runtime/, examples/, runtime/apus.safetensors,
runtime/readout.safetensors, runtime/vision/ — i.e. the official MLX snapshot.

No prefix state snapshot: the MLX runtime has no serialisable KV state, so the
daemon must run with --no-prefix-cache (apus_daemon_mlx.py injects it).

Two runtime optimisations are installed before any forward:
- paged MoE/PLE rows are read with ``os.preadv`` instead of numpy memmap
  fancy-indexing. Each decision streams ~8-10 GiB of 4-bit expert weights from
  the external exFAT snapshot; mmap page-faults and file-page cache thrash
  capped that at ~190 MiB/s, while pread slices reach ~500+ MiB/s and keep the
  process peak RSS near 3.6 GiB instead of ~10 GiB.
- the loaded network (weights, BF16 decision projections) is cached in-process
  and reused across decisions instead of being reconstructed per request.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

WIDTH = 2048

# One read-only descriptor per snapshot shard; shared across _PreadArray objects.
_FDS: dict[Path, int] = {}
_FDS_LOCK = threading.Lock()


class _PreadArray:
    """Read-only array-like for a packed safetensors tensor read via pread."""

    def __init__(self, path: Path, offset: int, shape, dtype):
        self.path = Path(path)
        self.offset = int(offset)
        self.shape = tuple(int(x) for x in shape)
        self.dtype = np.dtype(dtype)
        self.row_elems = int(np.prod(self.shape[1:])) if len(self.shape) > 1 else 1
        self.row_bytes = self.row_elems * self.dtype.itemsize
        with _FDS_LOCK:
            fd = _FDS.get(self.path)
            if fd is None:
                fd = os.open(str(self.path), os.O_RDONLY)
                _FDS[self.path] = fd
            self.fd = fd

    def __getitem__(self, rows):
        arr = np.asarray(rows)
        flat = arr.reshape(-1)
        out = np.empty((flat.size,) + self.shape[1:], dtype=self.dtype)
        buf = memoryview(out.reshape(flat.size, -1).view(np.uint8).reshape(-1))
        for j, r in enumerate(flat):
            r = int(r)
            if r < 0 or r >= self.shape[0]:
                raise IndexError(f"row {r} out of bounds for shape {self.shape}")
            base = self.offset + r * self.row_bytes
            start = j * self.row_bytes
            got = 0
            while got < self.row_bytes:
                n = os.preadv(self.fd, [buf[start + got:start + self.row_bytes]], base + got)
                if n <= 0:
                    raise OSError(f"short pread at {self.path}:{base + got}")
                got += n
        return out


def _patch_mapped_tables(mlx_runtime) -> None:
    tables_cls = mlx_runtime._MappedTables
    if getattr(tables_cls, "_pread_patched", False):
        return

    def _array(self, key, dtype):
        path = self.root / self.index[key]
        if path.parent != self.root or not path.name.startswith("model-"):
            raise ValueError("Unexpected MLX shard path")
        if path not in self.headers:
            with path.open("rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                if n > 16 << 20:
                    raise ValueError("Oversized MLX header")
                self.headers[path] = (n + 8, json.loads(f.read(n)))
        data, header = self.headers[path]
        spec = header[key]
        lo, hi = spec["data_offsets"]
        expected = "U32" if dtype == np.uint32 else "BF16"
        if (
            lo < 0
            or hi - lo != math.prod(spec["shape"]) * np.dtype(dtype).itemsize
            or spec["dtype"] != expected
        ):
            raise ValueError("Invalid MLX packed tensor " + key)
        return _PreadArray(path, data + lo, spec["shape"], dtype)

    tables_cls._array = _array
    tables_cls._pread_patched = True


def _patch_load_cache(mlx_runtime) -> None:
    if getattr(mlx_runtime, "_load_cached_patched", False):
        return
    orig_load = mlx_runtime._load
    cache: dict[tuple, object] = {}
    lock = threading.Lock()

    def cached_load(root, projections=None, *, paged=True):
        key = (
            str(Path(root)),
            str(Path(projections)) if projections is not None else None,
            bool(paged),
        )
        with lock:
            net = cache.get(key)
            if net is None:
                net = orig_load(root, projections, paged=paged)
                cache[key] = net
            return net

    mlx_runtime._load = cached_load
    mlx_runtime._load_cached_patched = True


def patch_runtime(mlx_runtime) -> None:
    _patch_mapped_tables(mlx_runtime)
    _patch_load_cache(mlx_runtime)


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

        patch_runtime(mlx_runtime)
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
        # MLX keeps thread-local streams; the cached model must always be
        # evaluated from the thread that loaded it. The HTTP daemon serves
        # each request on a fresh thread, so all MLX work runs here.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-forward")

    # -- core forward ------------------------------------------------------
    def _forward_impl(self, token_ids, pixel_values, image_grid_thw) -> np.ndarray:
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

    def forward(self, token_ids, *, pixel_values=None, image_grid_thw=None) -> np.ndarray:
        return self._executor.submit(
            self._forward_impl, list(token_ids), pixel_values, image_grid_thw
        ).result()

    def hidden(self, token_ids) -> np.ndarray:
        return self.forward(token_ids)

    # -- interface used by apus_daemon / apus_fast -------------------------
    def free(self, slot: int) -> None:  # no server-side snapshots in MLX mode
        return None

    def close(self, timeout: float = 0.0) -> None:
        self._executor.shutdown(wait=False)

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
