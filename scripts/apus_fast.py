"""Accelerated offline decisions with a persistent cpp_vision "serve" process.

The official runtime starts a fresh cpp_vision subprocess for every forward
pass, which pays model load + context setup + teardown again on every call.
This runner keeps one process alive, so after the first (cold) request the
model's touched pages and state stay resident and each decision only costs the
prefill itself.

Usage:
  python scripts/apus_fast.py decide --input apus-reflex4/examples/quick.jsonl --depth 3 --timing
  python scripts/apus_fast.py check --depth 1 --timing

The official snapshot (runtime/, examples/, GGUF files) is read from
./apus-reflex4 by default; set APUS_REFLEX4_ROOT to point somewhere else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(os.environ.get("APUS_REFLEX4_ROOT", str(ROOT / "apus-reflex4"))).resolve()
RUNTIME = UPSTREAM / "runtime"
EXAMPLES = UPSTREAM / "examples"
WIDTH = 2048
LIMIT = 4096
IMAGE_TOKEN = 248056
DEFAULT_EXE = ROOT / ".build" / "build-static" / "bin" / "cpp_vision_t.exe"
DEFAULT_VULKAN_EXE = ROOT / ".build" / "build-vulkan" / "bin" / "cpp_vision_t_vk.exe"
DEFAULT_CUDA_EXE = ROOT / ".build" / "build-cuda" / "bin" / "cpp_vision_t_cuda.exe"
DEFAULT_GGUF = UPSTREAM / "APUS-Reflex4-Q4_K_M.gguf"
DEFAULT_MMPROJ = UPSTREAM / "mmproj-Reflex4-F16.gguf"
PROJECTIONS = RUNTIME / "apus.safetensors"

# Server-side vision input policy. One image token covers a 32x32 pixel cell
# (patch_size 16 * merge_size 2); 360 tokens is the canonical 1-frame grid
# (24x15 = 768x480), and frames are never sent larger than 720p (1280x720).
VISION_ALIGN = 32
VISION_MIN_PIXELS = 65536
VISION_MAX_PIXELS = 16777216
DEFAULT_VISION_IMAGE_TOKENS = 360
DEFAULT_VISION_MAX_WIDTH = 1280
DEFAULT_VISION_MAX_HEIGHT = 720
DEFAULT_VISION_FRAMES = 1
VISION_CACHE_KEEP = 256


def default_exe(*, prefer_vulkan: bool = False, prefer_gpu: bool = False) -> Path:
    """Return the serve binary.

    With prefer_gpu (or legacy prefer_vulkan), pick the first available GPU
    vision build: CUDA, then Vulkan; otherwise the CPU build.
    """
    if prefer_gpu or prefer_vulkan:
        for candidate in (DEFAULT_CUDA_EXE, DEFAULT_VULKAN_EXE):
            if candidate.is_file():
                return candidate
    return DEFAULT_EXE


def vision_backend(exe: Path) -> str:
    """Classify a serve binary: 'cuda', 'vulkan', or 'cpu' (GPU tower capable or not)."""
    path = Path(exe)
    stem = path.stem.casefold()
    parent = str(path.parent).casefold()
    if stem.endswith("_cuda") or "build-cuda" in parent:
        return "cuda"
    if stem.endswith("_vk") or "vulkan" in parent:
        return "vulkan"
    return "cpu"


def is_gpu_exe(exe: Path) -> bool:
    """True for a CUDA or Vulkan serve build (GPU vision tower capable)."""
    return vision_backend(exe) != "cpu"


def is_vulkan_exe(exe: Path) -> bool:
    """True for a Vulkan-enabled serve build (kept for compatibility)."""
    return vision_backend(exe) == "vulkan"


def is_cuda_exe(exe: Path) -> bool:
    """True for a CUDA-enabled serve build."""
    return vision_backend(exe) == "cuda"


class HiddenServer:
    """Persistent child process speaking the serve protocol of cpp_vision.

    Protocol (host little-endian): each request starts with [int32 n][int32 op];
    op 0 full ([slot][save_at] + ids), op 1 restore ([slot] + ids), op 2 save
    ([slot]), op 3 continue (ids), op 4 free ([slot]), op 5 vision (frame
    payload + ids). Decode ops answer with n x 2048 float32 rows.
    """

    def __init__(self, exe: Path, gguf: Path, threads: int = 12,
                 log: Path | None = None, n_ctx: int = 4096,
                 mmproj: Path | None = None, vision_gpu: bool = False):
        exe = Path(exe).resolve(strict=True)
        gguf = Path(gguf).resolve(strict=True)
        if not 256 <= int(n_ctx) <= 65536:
            raise ValueError("n_ctx must be within 256..65536")
        self.mmproj = Path(mmproj).resolve(strict=True) if mmproj else None
        env = os.environ.copy()
        env["APUS_NCTX"] = str(int(n_ctx))
        if vision_gpu:
            env["APUS_VISION_GPU"] = "1"
        self.log_path = Path(log) if log else ROOT / ".build" / "apus_fast_server.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab", buffering=0)
        cmd = [str(exe), "serve", str(gguf), str(int(threads)), str(PROJECTIONS)]
        if self.mmproj is not None:
            cmd.append(str(self.mmproj))
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._log, env=env,
        )
        self.last_ms = 0.0
        try:
            batch = int(env.get("APUS_BATCH", "128"))
        except ValueError:
            batch = 128
        self.align = batch if 1 <= batch <= 4096 else 128
        self.exe, self.gguf, self.threads, self.n_ctx = exe, gguf, threads, int(n_ctx)
        self.vision_gpu = bool(vision_gpu)

    def _write(self, data: bytes) -> None:
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except OSError as exc:
            raise RuntimeError(self._failure("write", exc)) from exc

    def _rows(self, n: int) -> np.ndarray:
        if n == 0:
            return np.zeros((0, WIDTH), dtype="<f4")
        need = n * WIDTH * 4
        buf = self.proc.stdout.read(need)
        if buf is None or len(buf) != need:
            raise RuntimeError(self._failure("read", None, got=0 if buf is None else len(buf), need=need))
        return np.frombuffer(buf, dtype="<f4").reshape(n, WIDTH).copy()

    def _ids(self, token_ids, *, allow_empty: bool = False) -> np.ndarray:
        values = list(token_ids)
        if not allow_empty and not values:
            raise ValueError("Empty token prompt")
        if len(values) > self.n_ctx:
            raise ValueError(f"Prompt must have 1..{self.n_ctx} tokens, got {len(values)}")
        try:
            ids = np.asarray(values, dtype="<i4")
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Invalid token IDs") from exc
        if ids.ndim != 1 or ids.size != len(values) or (ids.size and (ids < 0).any()):
            raise ValueError("Invalid token IDs")
        return ids

    def full(self, token_ids, slot: int = -1, save_at: int = 0) -> np.ndarray:
        """Clear the context, prefill all tokens, optionally snapshot at save_at."""
        ids = self._ids(token_ids)
        n = int(ids.size)
        t0 = time.perf_counter()
        self._write(struct.pack("<iiii", n, 0, int(slot), int(save_at)) + ids.tobytes())
        rows = self._rows(n)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return rows

    def hidden(self, token_ids) -> np.ndarray:
        return self.full(token_ids)

    def restore_decode(self, slot: int, token_ids) -> np.ndarray:
        """Restore a snapshot and decode token_ids after it (may be empty)."""
        ids = self._ids(token_ids, allow_empty=True)
        n = int(ids.size)
        t0 = time.perf_counter()
        self._write(struct.pack("<iii", n, 1, int(slot)) + ids.tobytes())
        rows = self._rows(n)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return rows

    def save(self, slot: int) -> None:
        """Snapshot the current context state (after the last decoded token)."""
        self._write(struct.pack("<iii", 0, 2, int(slot)))

    def continue_decode(self, token_ids) -> np.ndarray:
        ids = self._ids(token_ids)
        n = int(ids.size)
        t0 = time.perf_counter()
        self._write(struct.pack("<ii", n, 3) + ids.tobytes())
        rows = self._rows(n)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return rows

    def free(self, slot: int) -> None:
        self._write(struct.pack("<iii", 0, 4, int(slot)))

    def vision_hidden(self, token_ids, frame_payload: bytes) -> np.ndarray:
        """Image prefill inside the persistent process (reuses the cached projector)."""
        ids = self._ids(token_ids)
        n = int(ids.size)
        t0 = time.perf_counter()
        self._write(struct.pack("<ii", n, 5) + frame_payload + ids.tobytes())
        rows = self._rows(n)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return rows

    def _failure(self, stage: str, exc, got: int = 0, need: int = 0) -> str:
        code = self.proc.poll()
        tail = ""
        try:
            tail = self.log_path.read_text("utf-8", errors="replace")[-1500:]
        except OSError:
            pass
        detail = f"{stage} failed (got {got}/{need} bytes, exit={code})"
        if exc is not None:
            detail += f": {exc}"
        return detail + ("\n--- server log tail ---\n" + tail.strip() if tail.strip() else "")

    def close(self, timeout: float = 30.0) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=timeout)
        except Exception:
            self.proc.kill()
        finally:
            try:
                self._log.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_forward(server: HiddenServer, threads: int, mmproj: Path | None):
    """Text and image rows both run inside the persistent server process."""
    sys.path.insert(0, str(RUNTIME))
    from cpp import _frame_payload

    def forward(token_ids, *, pixel_values=None, image_grid_thw=None):
        if pixel_values is None and image_grid_thw is None:
            if IMAGE_TOKEN in token_ids:
                raise ValueError("Missing pixels for image tokens")
            return server.hidden(token_ids)
        if server.mmproj is None and mmproj is None:
            raise ValueError("Vision requires pixels, grids and --mmproj")
        frames = _frame_payload(pixel_values, image_grid_thw)
        if int(np.count_nonzero(np.asarray(token_ids) == IMAGE_TOKEN)) * 4 != len(pixel_values):
            raise ValueError("Visual token count disagrees with patch count")
        return server.vision_hidden(token_ids, frames)

    return forward


def _lcp(a: np.ndarray, b: np.ndarray) -> int:
    """Longest common prefix length of two int32 token id arrays."""
    m = min(int(a.size), int(b.size))
    if m == 0:
        return 0
    diff = np.flatnonzero(a[:m] != b[:m])
    return int(diff[0]) if diff.size else m


class SessionPrefixCache:
    """Prefix state snapshot + cached hidden rows for one multi-step session.

    The server keeps a serialized hybrid memory state at snap_pos tokens; the
    client keeps the hidden rows for tokens [0, snap_pos). A new prompt that
    shares at least snap_pos tokens with the previous prompt restores the
    snapshot, decodes only the new tokens up to the common prefix, re-snapshots
    there, and decodes the remaining tokens (the new question/options).
    """

    def __init__(self, server: HiddenServer, slot: int, prefix_min: int = 32):
        self.server = server
        self.slot = int(slot)
        self.align = max(1, int(getattr(server, "align", 128)))
        self.prefix_min = max(1, int(prefix_min))
        self.prev_ids: np.ndarray | None = None
        self.snap_pos = 0
        self.prefix_rows: np.ndarray | None = None
        self.last_stats: dict = {}

    def invalidate(self) -> None:
        self.slot = None
        self.prev_ids = None
        self.snap_pos = 0
        self.prefix_rows = None
        self.last_stats = {}

    def forward(self, token_ids, n_ctx: int) -> np.ndarray:
        ids = np.asarray(list(token_ids), dtype="<i4")
        n = int(ids.size)
        if not 1 <= n <= n_ctx:
            raise ValueError(f"Prompt must have 1..{n_ctx} tokens, got {n}")
        t0 = time.perf_counter()
        reused = 0
        decoded = n
        action = "full"
        rows = None
        align = self.align

        def aligned_save_point(b: int) -> int:
            candidate = (b // align) * align
            return candidate if candidate >= self.prefix_min and candidate <= n else 0

        has_snapshot = self.slot is not None and self.snap_pos > 0 and self.prefix_rows is not None
        if not has_snapshot:
            save_at = 0
            if self.slot is not None and self.prev_ids is not None:
                save_at = aligned_save_point(_lcp(ids, self.prev_ids))
            rows = self.server.full(ids, slot=self.slot if self.slot is not None else -1, save_at=save_at)
            if save_at > 0:
                self.prefix_rows = rows[:save_at].copy()
                self.snap_pos = save_at
            else:
                self.prefix_rows = None
                self.snap_pos = 0
        else:
            k = self.snap_pos
            b = _lcp(ids, self.prev_ids) if self.prev_ids is not None else 0
            if b < k:
                # The snapshot is past the divergence point: prefill again.
                save_at = aligned_save_point(b)
                rows = self.server.full(ids, slot=self.slot if self.slot is not None else -1, save_at=save_at)
                if save_at > 0:
                    self.prefix_rows = rows[:save_at].copy()
                    self.snap_pos = save_at
                else:
                    self.prefix_rows = None
                    self.snap_pos = 0
                action = "refill"
            elif b == n == k:
                rows = self.prefix_rows[:n].copy()
                reused = n
                decoded = 0
                action = "cached"
            else:
                # Snapshots live on batch boundaries, so the continued decode
                # splits into the same batches as a cold full prefill.
                aligned = k + ((b - k) // align) * align
                old_prefix = self.prefix_rows
                if aligned > k:
                    mid = self.server.restore_decode(self.slot, ids[k:aligned])
                    self.server.save(self.slot)
                    mid_rows = mid
                    new_prefix = np.concatenate([old_prefix[:k], mid], axis=0)
                else:
                    self.server.restore_decode(self.slot, [])
                    mid_rows = np.zeros((0, WIDTH), dtype="<f4")
                    new_prefix = old_prefix
                if aligned < n:
                    tail = self.server.continue_decode(ids[aligned:])
                else:
                    tail = np.zeros((0, WIDTH), dtype="<f4")
                parts = [x for x in (old_prefix[:k], mid_rows, tail) if x.shape[0] > 0]
                if not parts:
                    raise RuntimeError("prefix cache produced no hidden rows")
                rows = np.concatenate(parts, axis=0)
                self.prefix_rows = new_prefix
                self.snap_pos = aligned
                reused = aligned
                decoded = n - aligned
                action = "resume"
        if rows.shape != (n, WIDTH):
            raise RuntimeError(f"prefix cache produced {rows.shape} rows, want {(n, WIDTH)}")
        self.prev_ids = ids
        self.server.last_ms = (time.perf_counter() - t0) * 1000.0
        self.last_stats = {"action": action, "total": n, "reused": reused, "decoded": decoded}
        return rows


def vision_cache_dir() -> Path:
    return ROOT / ".build" / "vision_frames"


def plan_vision_dims(width: int, height: int, *, max_side: int = 0,
                     image_tokens: int = 0, max_width: int = 0,
                     max_height: int = 0) -> tuple[int, int]:
    """Choose the final 32-aligned frame size the official processor will keep.

    Image tokens are 32x32 pixel grid cells. The chosen size keeps each frame
    within the token budget and the pixel caps, never upsizes except for the
    official shortest_edge minimum, and already lies on the processor's grid so
    the processor does not resample it a second time.
    """
    w, h = max(1, int(width)), max(1, int(height))
    scale = 1.0
    if image_tokens and image_tokens > 0:
        native_tokens = (w / VISION_ALIGN) * (h / VISION_ALIGN)
        scale = min(scale, math.sqrt(float(image_tokens) / native_tokens))
    if max_side and max_side > 0:
        scale = min(scale, float(max_side) / max(w, h))
    if max_width and max_width > 0:
        scale = min(scale, float(max_width) / w)
    if max_height and max_height > 0:
        scale = min(scale, float(max_height) / h)
    tw = max(1, int(round(w * scale / VISION_ALIGN)))
    th = max(1, int(round(h * scale / VISION_ALIGN)))
    while image_tokens and image_tokens > 0 and tw * th > image_tokens and (tw > 1 or th > 1):
        excess_w = tw - w * scale / VISION_ALIGN
        excess_h = th - h * scale / VISION_ALIGN
        if excess_w >= excess_h and tw > 1:
            tw -= 1
        elif th > 1:
            th -= 1
        else:
            break
    nw, nh = tw * VISION_ALIGN, th * VISION_ALIGN
    area = nw * nh
    if area < VISION_MIN_PIXELS:
        beta = math.sqrt(VISION_MIN_PIXELS / float(area))
        nw = int(math.ceil(nw * beta / VISION_ALIGN)) * VISION_ALIGN
        nh = int(math.ceil(nh * beta / VISION_ALIGN)) * VISION_ALIGN
    elif area > VISION_MAX_PIXELS:
        beta = math.sqrt(area / float(VISION_MAX_PIXELS))
        nw = max(VISION_ALIGN, int(math.floor(nw / beta / VISION_ALIGN)) * VISION_ALIGN)
        nh = max(VISION_ALIGN, int(math.floor(nh / beta / VISION_ALIGN)) * VISION_ALIGN)
    return nw, nh


def _vision_tag(max_side: int, image_tokens: int, max_width: int, max_height: int) -> str:
    return f"{int(max_side)}:{int(image_tokens)}:{int(max_width)}:{int(max_height)}:grid3"


def _render_vision_bytes(data: bytes, *, max_side: int, image_tokens: int,
                         max_width: int, max_height: int) -> bytes:
    if not any(v > 0 for v in (max_side, image_tokens, max_width, max_height)):
        return data
    from io import BytesIO
    from PIL import Image
    with Image.open(BytesIO(data)) as im:
        im = im.convert("RGB")
        w, h = im.size
        nw, nh = plan_vision_dims(w, h, max_side=max_side, image_tokens=image_tokens,
                                  max_width=max_width, max_height=max_height)
        if (nw, nh) == (w, h):
            return data
        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
        out = BytesIO()
        im.resize((nw, nh), resample).save(out, format="PNG")
        return out.getvalue()


def _prune_vision_cache(cache_root: Path, keep: int = VISION_CACHE_KEEP) -> None:
    try:
        files = sorted((p for p in cache_root.glob("*.png") if p.is_file()),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return
    if len(files) <= keep:
        return
    for old in files[keep:]:
        try:
            old.unlink()
        except OSError:
            pass


def cache_vision_frame(data: bytes, *, cache_root: Path, max_side: int = 0,
                       image_tokens: int = 0, max_width: int = 0,
                       max_height: int = 0) -> str:
    """Cache one frame under its content+sizing hash; return its relative name."""
    cache_root.mkdir(parents=True, exist_ok=True)
    tag = _vision_tag(max_side, image_tokens, max_width, max_height)
    key = hashlib.sha256(data + b"\x00" + tag.encode()).hexdigest()[:20]
    name = key + ".png"
    out_path = cache_root / name
    if not out_path.exists():
        rendered = _render_vision_bytes(data, max_side=max_side, image_tokens=image_tokens,
                                        max_width=max_width, max_height=max_height)
        tmp = cache_root / f"{name}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_bytes(rendered)
        tmp.replace(out_path)
        _prune_vision_cache(cache_root)
    return name


def prepare_vision_row(row: dict, *, source_root: Path, cache_root: Path,
                       max_side: int = 0, image_tokens: int = 0,
                       max_width: int = 0, max_height: int = 0) -> dict:
    """Materialize a row's frames into cache_root on the final vision grid.

    Paths resolve under source_root (official examples or --media-root) and are
    cached by content plus sizing parameters, so identical frames are resized
    once and the read-only official snapshot is never modified. Rows without
    frames or with invalid frame entries are returned unchanged for the official
    validator.
    """
    if "frames" not in row or not isinstance(row.get("frames"), list):
        return row
    names = []
    for name in row["frames"]:
        if not isinstance(name, str) or not name.strip():
            return row
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            return row
        src = (source_root / rel).resolve()
        if not src.is_file() or not 0 < src.stat().st_size <= 16 * 1024**2:
            return row
        names.append(cache_vision_frame(src.read_bytes(), cache_root=cache_root,
                                        max_side=max_side, image_tokens=image_tokens,
                                        max_width=max_width, max_height=max_height))
    out = dict(row)
    out["frames"] = names
    return out


def vision_grid_tokens(width: int, height: int) -> int:
    """Image token count the official processor produces for a width x height frame."""
    scale = 1.0
    resized = False
    w = max(VISION_ALIGN, int(round(width / VISION_ALIGN)) * VISION_ALIGN)
    h = max(VISION_ALIGN, int(round(height / VISION_ALIGN)) * VISION_ALIGN)
    area = w * h
    if area > VISION_MAX_PIXELS:
        beta = math.sqrt(width * height / float(area))
        resized = True
        w = max(VISION_ALIGN, int(math.floor(width / beta / VISION_ALIGN)) * VISION_ALIGN)
        h = max(VISION_ALIGN, int(math.floor(height / beta / VISION_ALIGN)) * VISION_ALIGN)
    elif area < VISION_MIN_PIXELS:
        beta = math.sqrt(VISION_MIN_PIXELS / float(area))
        resized = True
        w = max(VISION_ALIGN, int(math.ceil(width * beta / VISION_ALIGN)) * VISION_ALIGN)
        h = max(VISION_ALIGN, int(math.ceil(height * beta / VISION_ALIGN)) * VISION_ALIGN)
    return (w // VISION_ALIGN) * (h // VISION_ALIGN)


def vision_frame_info(names, cache_root: Path) -> dict:
    """Summarize cached frames: pixel sizes and image-token grid cells."""
    from PIL import Image
    sizes, tokens = [], []
    for name in names:
        with Image.open(cache_root / name) as im:
            w, h = im.size
        sizes.append([w, h])
        tokens.append(vision_grid_tokens(w, h))
    return {"frames": len(sizes), "frame_sizes": sizes, "image_tokens": sum(tokens),
            "image_tokens_per_frame": tokens}


def run_decide(args) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(RUNTIME))
    from decision import DecisionRuntime

    gguf = Path(args.gguf).resolve()
    exe = Path(args.exe).resolve()
    mmproj = Path(args.mmproj).resolve() if args.mmproj else None
    source_media = Path(args.media_root) if args.media_root else EXAMPLES
    cache_root = None
    if any(v > 0 for v in (args.vision_max_side, args.vision_image_tokens,
                           args.vision_max_width, args.vision_max_height)):
        cache_root = vision_cache_dir()
        cache_root.mkdir(parents=True, exist_ok=True)
    media_root = cache_root if cache_root is not None else source_media
    session = DecisionRuntime(UPSTREAM, max_length=args.n_ctx, media_root=media_root)
    inputs = args.input or (EXAMPLES / "smoke.jsonl")
    rows = [json.loads(line) for line in Path(inputs).read_text("utf-8").splitlines() if line.strip()]
    if not rows:
        print("Empty decision file: " + str(inputs), file=sys.stderr)
        return 2

    t_init = time.perf_counter()
    with HiddenServer(exe, gguf, threads=args.threads, log=args.server_log,
                      n_ctx=args.n_ctx, mmproj=mmproj,
                      vision_gpu=getattr(args, "vision_gpu", False)) as server:
        forward = make_forward(server, args.threads, mmproj)
        if args.timing:
            print(f"[apus_fast] server ready in {time.perf_counter() - t_init:.2f}s "
                  f"({gguf.name}, threads={args.threads}, n_ctx={args.n_ctx})", file=sys.stderr)
        for index, row in enumerate(rows):
            if cache_root is not None:
                row = prepare_vision_row(row, source_root=source_media, cache_root=cache_root,
                                         max_side=args.vision_max_side,
                                         image_tokens=args.vision_image_tokens,
                                         max_width=args.vision_max_width,
                                         max_height=args.vision_max_height)
            t0 = time.perf_counter()
            result = session.predict(row, forward, depth=args.depth)
            total = (time.perf_counter() - t0) * 1000.0
            if args.timing:
                print(f"[apus_fast] row={row.get('id', index)} forward={server.last_ms:.0f}ms "
                      f"total={total:.0f}ms selected={result['selected']}", file=sys.stderr)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Persistent-server decision runner for APUS-Reflex4")
    sub = p.add_subparsers(dest="command")
    for name in ("decide", "check"):
        s = sub.add_parser(name, help="run decisions from a JSONL file")
        s.add_argument("--input", type=Path, default=None)
        s.add_argument("--depth", type=int, choices=(1, 2, 3), default=3)
        s.add_argument("--threads", type=int, default=12)
        s.add_argument("--n-ctx", type=int, default=4096,
                       help="context window in tokens (256..65536); raise for long game states")
        s.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
        s.add_argument("--exe", type=Path, default=DEFAULT_EXE)
        s.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
        s.add_argument("--media-root", type=Path, default=None)
        s.add_argument("--vision-max-side", type=int, default=0,
                       help="cap frame longest side at N pixels (multiple of 32); 0 disables")
        s.add_argument("--vision-image-tokens", type=int, default=0,
                       help="target image tokens per frame (32x32 px cells); 0 disables")
        s.add_argument("--vision-max-width", type=int, default=0,
                       help="cap frame width in pixels; 0 disables")
        s.add_argument("--vision-max-height", type=int, default=0,
                       help="cap frame height in pixels; 0 disables")
        s.add_argument("--vision-gpu", action="store_true",
                       help="run the vision tower on the GPU (needs the CUDA or Vulkan build)")
        s.add_argument("--server-log", type=Path, default=None)
        s.add_argument("--timing", action="store_true")
    args = p.parse_args(argv)
    if args.command in ("decide", "check"):
        if args.command == "check" and args.input is None:
            args.input = EXAMPLES / "smoke.jsonl"
        return run_decide(args)
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
