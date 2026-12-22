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
DEFAULT_GGUF = UPSTREAM / "APUS-Reflex4-Q4_K_M.gguf"
DEFAULT_MMPROJ = UPSTREAM / "mmproj-Reflex4-F16.gguf"
PROJECTIONS = RUNTIME / "apus.safetensors"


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


def prepare_vision_row(row: dict, *, source_root: Path, cache_root: Path, max_side: int) -> dict:
    """Resize frames to max_side and point the row at cached copies under cache_root.

    Dimensions are aligned to multiples of 32 patches. When the scaled frame falls
    below the official processor minimum area (shortest_edge = 65536, i.e. the
    processor would upscale it to the smallest 32-aligned grid such as 352x224),
    the original is resized straight to that grid instead of writing a smaller
    frame that the processor would resample again. Rows without frames or with
    invalid frame entries are returned unchanged for the official validator.
    """
    align, min_pixels, max_pixels = 32, 65536, 16777216
    if not max_side or "frames" not in row or not isinstance(row.get("frames"), list):
        return row
    from io import BytesIO
    names = []
    for name in row["frames"]:
        if not isinstance(name, str) or not name.strip():
            return row
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            return row
        src = (source_root / rel).resolve()
        if not src.is_file():
            return row
        data = src.read_bytes()
        key = hashlib.sha256(data + b"\x00" + (str(int(max_side)) + ":grid2").encode()).hexdigest()[:20]
        out_name = key + ".png"
        out_path = cache_root / out_name
        names.append(out_name)
        if out_path.exists():
            continue
        from PIL import Image
        tmp = out_path.with_suffix(".tmp")
        with Image.open(BytesIO(data)) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = min(1.0, float(max_side) / max(w, h))
            nw = max(align, int(round(w * scale / align)) * align)
            nh = max(align, int(round(h * scale / align)) * align)
            area = nw * nh
            if area < min_pixels:
                beta = math.sqrt(min_pixels / float(area))
                nw = int(math.ceil(nw * beta / align)) * align
                nh = int(math.ceil(nh * beta / align)) * align
            elif area > max_pixels:
                beta = math.sqrt(area / float(max_pixels))
                nw = max(align, int(math.floor(nw / beta / align)) * align)
                nh = max(align, int(math.floor(nh / beta / align)) * align)
            if (nw, nh) == (w, h):
                tmp.write_bytes(data)
            else:
                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
                im.resize((nw, nh), resample).save(tmp, format="PNG")
        tmp.replace(out_path)
    out = dict(row)
    out["frames"] = names
    return out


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
    if args.vision_max_side > 0:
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
                                         max_side=args.vision_max_side)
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
                       help="downscale frames so max(w,h) <= N (multiple of 32); 0 disables")
        s.add_argument("--vision-gpu", action="store_true",
                       help="run the vision tower on the GPU (needs the Vulkan build)")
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
