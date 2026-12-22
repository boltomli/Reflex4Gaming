"""Long-running local HTTP decision daemon for APUS-Reflex4.

Keeps the persistent cpp_vision server and the torch decision head warm, so a
game client can ask for decisions over localhost without paying model load.

Two ways to call it:
  1. Stateless rows in the official examples/*.jsonl schema (POST /decide).
  2. Stateful game sessions (POST /session/observe + POST /session/decide):
     the server keeps a compact digest plus a recent-events ring buffer per
     session and assembles the "state" text of each decision row itself, so a
     game client only sends short incremental observations.

Start:
  python scripts/apus_daemon.py --port 8765 --threads 12 --depth 3 [--n-ctx 4096]

For a game's fast path pass small session caps, e.g.:
  --max-recent 6 --max-digest 6 --max-state-chars 300

Endpoints:
  GET  /health
  POST /warmup                 {"session_id": optional} -> loads model/context
  POST /decide                 one full decision row (official schema, optional "depth")
  POST /decide/batch           JSON array or JSONL of rows
  POST /session/reset          {"session_id": "..."} -> clears that session's memory
  POST /session/observe        {"session_id", "text", "kind": "event"|"fact"}
  POST /session/decide         {"session_id", "question", "options", "kind", "option_ids"?, "depth"?, "id"?}
  POST /session/state          {"session_id"} -> current assembled state text
"""

from __future__ import annotations

import argparse
import base64
import binascii
import collections
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import apus_fast as af


class SessionState:
    """Server-side compact memory for one game session."""

    def __init__(self, sid: str, max_recent: int, max_digest: int, max_chars: int):
        self.id = sid
        self.max_recent = max_recent
        self.max_digest = max_digest
        self.max_chars = max_chars
        self.digest: list[str] = []
        self.recent: collections.deque[str] = collections.deque(maxlen=max_recent)
        self.turns = 0
        self.updated = time.time()
        self.cache = None  # attached SessionPrefixCache (set by Engine)

    def observe(self, text: str, kind: str = "event") -> None:
        text = " ".join(str(text).split())
        if not text:
            raise ValueError("empty observation text")
        if kind == "fact":
            self.digest.append(text)
            if len(self.digest) > self.max_digest:
                self.digest = self.digest[-self.max_digest:]
        elif kind == "event":
            self.recent.append(text)
        else:
            raise ValueError("kind must be 'event' or 'fact'")
        self.updated = time.time()

    def set_digest(self, lines) -> None:
        if not isinstance(lines, list) or not all(isinstance(x, str) and x.strip() for x in lines):
            raise ValueError("digest must be a list of non-empty strings")
        self.digest = [" ".join(x.split()) for x in lines][-self.max_digest:]
        self.updated = time.time()

    def state_text(self) -> str:
        parts = []
        if self.digest:
            parts.append("【已确认的事实与计划】\n" + "\n".join("- " + x for x in self.digest))
        if self.recent:
            parts.append("【最近发生的事件（旧→新）】\n" + "\n".join("- " + x for x in self.recent))
        text = "\n".join(parts)
        if len(text) > self.max_chars:
            # Keep the tail (most recent) and mark the cut so the prompt stays bounded.
            text = "（更早的记录已省略）\n" + text[-self.max_chars:]
        return text

    def record_decision(self, question: str, selected: str) -> None:
        self.turns += 1
        self.recent.append(f"第{self.turns}步：面对「{question}」选择了「{selected}」")
        self.updated = time.time()

    def summary(self) -> dict:
        out = {"id": self.id, "digest_lines": len(self.digest), "recent_lines": len(self.recent),
               "turns": self.turns, "state_chars": len(self.state_text())}
        if self.cache is not None and self.cache.slot is not None:
            out["cache"] = {"slot": self.cache.slot, "snap_pos": self.cache.snap_pos}
        return out


class Engine:
    def __init__(self, args):
        self.args = args
        exe = Path(args.exe) if args.exe is not None else af.default_exe(
            prefer_gpu=bool(args.vision_gpu))
        # A GPU vision tower needs a CUDA or Vulkan build; a CPU build silently uses CPU.
        self.vision_gpu = bool(args.vision_gpu) and af.is_gpu_exe(exe)
        self.vision_build = af.vision_backend(exe)
        self.exe = exe
        log = Path(args.server_log) if args.server_log else af.ROOT / ".build" / "apus_daemon_server.log"
        mmproj = Path(args.mmproj) if args.mmproj else None
        self.server = af.HiddenServer(exe, Path(args.gguf), threads=args.threads,
                                      log=log, n_ctx=args.n_ctx, mmproj=mmproj,
                                      vision_gpu=self.vision_gpu)
        self.forward = af.make_forward(self.server, args.threads, mmproj)
        sys.path.insert(0, str(af.RUNTIME))
        from decision import DecisionRuntime
        self.source_media_root = Path(args.media_root) if args.media_root else af.EXAMPLES
        # All frames a decision runs on live here: inline client captures are
        # stored directly on the final vision grid and official example frames
        # are copied/resized into it, so the official snapshot stays read-only.
        self.frame_store = af.vision_cache_dir()
        self.frame_store.mkdir(parents=True, exist_ok=True)
        self.media_root = self.frame_store
        self.session = DecisionRuntime(af.UPSTREAM, max_length=args.n_ctx,
                                       media_root=self.media_root)
        self.lock = threading.RLock()
        self.started = time.time()
        self.requests = 0
        self.last_total_ms = None
        self.sessions: dict[str, SessionState] = {}
        self.slot_owner: dict[int, str] = {}
        self.warm = False

    # ---- helpers ---------------------------------------------------------
    def _drop_cache(self, st: SessionState) -> None:
        if st.cache is None:
            return
        slot = st.cache.slot
        if slot is not None:
            try:
                self.server.free(slot)
            except Exception:
                pass
            if self.slot_owner.get(slot) == st.id:
                del self.slot_owner[slot]
        st.cache.invalidate()

    def _allocate_slot(self, sid: str) -> int | None:
        limit = max(1, int(self.args.prefix_slots))
        for slot in range(limit):
            if slot not in self.slot_owner:
                self.slot_owner[slot] = sid
                return slot
        owned = [(self.sessions[o].updated, slot, o) for slot, o in self.slot_owner.items()
                 if o in self.sessions]
        if owned:
            _, slot, old_sid = min(owned)
            old = self.sessions.get(old_sid)
            if old is not None:
                self._drop_cache(old)
            self.slot_owner[slot] = sid
            return slot
        for slot in list(self.slot_owner):
            try:
                self.server.free(slot)
            except Exception:
                pass
        self.slot_owner.clear()
        self.slot_owner[0] = sid
        return 0

    def _session(self, sid: str, create: bool = True) -> SessionState:
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError("session_id must be a non-empty string")
        self._expire_sessions()
        st = self.sessions.get(sid)
        if st is None:
            if not create:
                raise KeyError("unknown session: " + sid)
            st = SessionState(sid, self.args.max_recent, self.args.max_digest, self.args.max_state_chars)
            if self.args.prefix_cache:
                slot = self._allocate_slot(sid)
                if slot is not None:
                    st.cache = af.SessionPrefixCache(self.server, slot, prefix_min=self.args.prefix_min)
            self.sessions[sid] = st
        return st

    def _expire_sessions(self) -> None:
        if self.args.session_idle <= 0:
            return
        now = time.time()
        for sid in [k for k, v in self.sessions.items() if now - v.updated > self.args.session_idle]:
            st = self.sessions.pop(sid)
            self._drop_cache(st)

    def _inline_frames(self, body: dict) -> list[bytes]:
        """Decode optional inline base64 frame(s) from a request."""
        frame_b64 = body.get("frame_b64")
        frames_b64 = body.get("frames_b64")
        if frame_b64 is not None and frames_b64 is not None:
            raise ValueError("send either frame_b64 or frames_b64, not both")
        values = frames_b64 if frames_b64 is not None else ([frame_b64] if frame_b64 is not None else None)
        if values is None:
            return []
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list) or not values:
            raise ValueError("frames_b64 must be a non-empty list of base64 strings")
        if len(values) not in (1, 6):
            raise ValueError("provide one image or six ordered frames")
        if len(values) > int(self.args.vision_frames):
            raise ValueError(f"server allows at most {self.args.vision_frames} frame(s) per decision; "
                             "start apus_daemon.py with --vision-frames 6 for six-frame clips")
        decoded = []
        for index, value in enumerate(values):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"frame {index} must be a non-empty base64 string")
            text = value.strip()
            if text.startswith("data:"):
                comma = text.find(",")
                if comma < 0:
                    raise ValueError(f"frame {index} has an invalid data URL")
                text = text[comma + 1:]
            try:
                raw = base64.b64decode("".join(text.split()), validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"frame {index} is not valid base64: {exc}") from exc
            if not 0 < len(raw) <= 16 * 1024**2:
                raise ValueError(f"frame {index} must be 1 byte..16 MiB")
            decoded.append(raw)
        return decoded

    def _decide_row(self, row: dict, depth: int | None = None, cache=None) -> dict:
        """Run one official-schema row. Extra transport keys are stripped first."""
        row = dict(row)
        depth = int(row.pop("depth", self.args.depth if depth is None else depth))
        if depth not in (1, 2, 3):
            raise ValueError("depth must be 1, 2 or 3")
        inline = self._inline_frames({key: row.pop(key, None) for key in ("frame_b64", "frames_b64")})
        if inline:
            if "frames" in row:
                raise ValueError("send frames either inline (frame_b64/frames_b64) or as media paths, not both")
            row["frames"] = [
                af.cache_vision_frame(data, cache_root=self.frame_store,
                                      max_side=self.args.vision_max_side,
                                      image_tokens=self.args.vision_image_tokens,
                                      max_width=self.args.vision_max_width,
                                      max_height=self.args.vision_max_height)
                for data in inline
            ]
        elif "frames" in row and isinstance(row.get("frames"), list):
            if len(row["frames"]) > int(self.args.vision_frames):
                raise ValueError(f"server allows at most {self.args.vision_frames} frame(s) per decision; "
                                 "start apus_daemon.py with --vision-frames 6 for six-frame clips")
            row = af.prepare_vision_row(row, source_root=self.source_media_root,
                                        cache_root=self.frame_store,
                                        max_side=self.args.vision_max_side,
                                        image_tokens=self.args.vision_image_tokens,
                                        max_width=self.args.vision_max_width,
                                        max_height=self.args.vision_max_height)
        vision = None
        frames = row.get("frames")
        if (isinstance(frames, list) and frames
                and all(isinstance(name, str) and (self.frame_store / name).is_file() for name in frames)):
            try:
                vision = af.vision_frame_info(frames, self.frame_store)
                vision["gpu"] = bool(self.vision_gpu)
            except Exception:
                vision = None
        t0 = time.perf_counter()
        with self.lock:
            if cache is not None:
                cache.last_stats = {}

                def forward(token_ids, *, pixel_values=None, image_grid_thw=None):
                    if pixel_values is None and image_grid_thw is None:
                        return cache.forward(token_ids, self.args.n_ctx)
                    return self.forward(token_ids, pixel_values=pixel_values,
                                        image_grid_thw=image_grid_thw)
            else:
                forward = self.forward
            result = self.session.predict(row, forward, depth=depth)
            self.requests += 1
            self.last_total_ms = (time.perf_counter() - t0) * 1000.0
            timing = {"forward": round(self.server.last_ms, 1),
                      "total": round(self.last_total_ms, 1)}
            if cache is not None and cache.last_stats:
                timing["reused_tokens"] = int(cache.last_stats.get("reused", 0))
                timing["decoded_tokens"] = int(cache.last_stats.get("decoded", 0))
                timing["prefix_action"] = cache.last_stats.get("action", "")
            result["timing_ms"] = timing
            result["model"] = {"gguf": Path(self.args.gguf).name, "n_ctx": self.args.n_ctx}
            if vision is not None:
                result["vision"] = vision
        return result

    # ---- public operations ----------------------------------------------
    def warmup(self) -> dict:
        t0 = time.perf_counter()
        with self.lock:
            if not self.warm:
                self.server.hidden([1])
                self.warm = True
        return {"warmed": True, "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    def decide(self, row: dict) -> dict:
        return self._decide_row(row)

    def session_decide(self, body: dict) -> dict:
        sid = body.get("session_id")
        if not sid:
            raise ValueError("missing session_id")
        question = body.get("question")
        options = body.get("options")
        kind = body.get("kind", "choice")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(options, list) or not 2 <= len(options) <= 255:
            raise ValueError("options must be a list of 2..255 entries")
        option_ids = body.get("option_ids")
        if option_ids is None:
            option_ids = ["false", "true"] if kind == "noul" else [str(i) for i in range(len(options))]
        depth = body.get("depth")
        with self.lock:
            st = self._session(sid)
            state = st.state_text()
            if not state:
                state = "（暂无更多记录）"
            row = {
                "id": str(body.get("id") or f"{sid}-{st.turns + 1}"),
                "kind": kind, "state": state, "question": question,
                "options": options, "option_ids": option_ids,
            }
            for key in ("frame_b64", "frames_b64"):
                if key in body:
                    row[key] = body[key]
            result = self._decide_row(row, depth=depth, cache=st.cache)
            label = options[option_ids.index(result["selected"])] if result["selected"] in option_ids else result["selected"]
            if body.get("remember", True):
                st.record_decision(question, str(label))
            result["selected_label"] = label
            result["session"] = st.summary()
        return result

    def session_observe(self, body: dict) -> dict:
        sid = body.get("session_id")
        if not sid:
            raise ValueError("missing session_id")
        with self.lock:
            st = self._session(sid)
            if "digest" in body:
                st.set_digest(body["digest"])
            if "text" in body:
                st.observe(body["text"], body.get("kind", "event"))
            return {"ok": True, "session": st.summary()}

    def session_reset(self, body: dict) -> dict:
        sid = body.get("session_id")
        if not sid:
            raise ValueError("missing session_id")
        with self.lock:
            st = self.sessions.pop(sid, None)
            if st is not None:
                self._drop_cache(st)
            return {"ok": True, "reset": sid}

    def session_state(self, body: dict) -> dict:
        sid = body.get("session_id")
        if not sid:
            raise ValueError("missing session_id")
        with self.lock:
            st = self._session(sid, create=False)
            return {"session": st.summary(), "state": st.state_text()}

    def health(self) -> dict:
        with self.lock:
            self._expire_sessions()
            return {
                "ok": True, "gguf": Path(self.args.gguf).name, "threads": self.args.threads,
                "n_ctx": self.args.n_ctx, "default_depth": self.args.depth,
                "warmed": self.warm, "uptime_s": round(time.time() - self.started, 1),
                "requests": self.requests,
                "last_total_ms": None if self.last_total_ms is None else round(self.last_total_ms, 1),
                "prefix_cache": bool(self.args.prefix_cache),
                "prefix_min": self.args.prefix_min,
                "vision_max_side": self.args.vision_max_side,
                "vision_gpu": bool(self.vision_gpu),
                "vision_image_tokens": self.args.vision_image_tokens,
                "vision_max_width": self.args.vision_max_width,
                "vision_max_height": self.args.vision_max_height,
                "vision_frames": self.args.vision_frames,
                "vision_exe": Path(self.exe).name,
                "vision_build": self.vision_build,
                "sessions": [s.summary() for s in self.sessions.values()],
            }

    def close(self):
        self.server.close()


def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[apus_daemon] " + (fmt % args) + "\n")

        def _send(self, status: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 32 * 1024 * 1024:
                raise ValueError("request body too large")
            return self.rfile.read(length) if length else b""

        def _json(self) -> dict:
            obj = json.loads(self._body().decode("utf-8") or "{}")
            if not isinstance(obj, dict):
                raise ValueError("expected one JSON object")
            return obj

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path in ("/health", ""):
                self._send(200, engine.health())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            try:
                if path == "/decide":
                    self._send(200, engine.decide(self._json()))
                elif path == "/decide/batch":
                    text = self._body().decode("utf-8").strip()
                    rows = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
                    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                        raise ValueError("expected a JSON array or JSONL of objects")
                    self._send(200, {"results": [engine.decide(row) for row in rows]})
                elif path == "/warmup":
                    self._send(200, engine.warmup())
                elif path == "/session/reset":
                    self._send(200, engine.session_reset(self._json()))
                elif path == "/session/observe":
                    self._send(200, engine.session_observe(self._json()))
                elif path == "/session/decide":
                    self._send(200, engine.session_decide(self._json()))
                elif path == "/session/state":
                    self._send(200, engine.session_state(self._json()))
                else:
                    self._send(404, {"error": "not found"})
            except KeyError as exc:
                self._send(404, {"error": "KeyError: " + str(exc)})
            except Exception as exc:
                self._send(400, {"error": type(exc).__name__ + ": " + str(exc)})

    return Handler


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="APUS-Reflex4 local decision daemon")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--gguf", type=Path, default=af.DEFAULT_GGUF)
    p.add_argument("--exe", type=Path, default=None,
                   help="serve executable; default prefers a CUDA build, then the Vulkan build, when GPU vision is on, else the CPU build")
    p.add_argument("--n-ctx", type=int, default=4096,
                   help="context window in tokens (256..65536); raise for long game states")
    p.add_argument("--depth", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--mmproj", type=Path, default=af.DEFAULT_MMPROJ)
    p.add_argument("--media-root", type=Path, default=None,
                   help="root for frames referenced by media path in /decide rows (default: official examples)")
    p.add_argument("--vision-max-side", type=int, default=0,
                   help="extra cap: longest frame side <= N pixels (multiple of 32); 0 disables")
    p.add_argument("--vision-image-tokens", type=int, default=af.DEFAULT_VISION_IMAGE_TOKENS,
                   help="target image tokens per frame (32x32 px cells; default 360)")
    p.add_argument("--vision-max-width", type=int, default=af.DEFAULT_VISION_MAX_WIDTH,
                   help="max frame width in pixels (default 1280)")
    p.add_argument("--vision-max-height", type=int, default=af.DEFAULT_VISION_MAX_HEIGHT,
                   help="max frame height in pixels (default 720)")
    p.add_argument("--vision-frames", type=int, choices=(1, 6), default=af.DEFAULT_VISION_FRAMES,
                   help="max frames accepted per image decision (default 1; 6 enables six-frame clips)")
    p.add_argument("--vision-gpu", action=argparse.BooleanOptionalAction, default=True,
                   help="run the vision tower on the GPU when a CUDA/Vulkan build is used (default on)")
    p.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True,
                   help="keep a per-session prefix state snapshot for multi-step prompts")
    p.add_argument("--prefix-min", type=int, default=32,
                   help="minimum shared prefix tokens before a snapshot is kept")
    p.add_argument("--prefix-slots", type=int, default=8,
                   help="maximum number of sessions holding a server snapshot slot")
    p.add_argument("--server-log", type=Path, default=None)
    p.add_argument("--max-recent", type=int, default=24, help="recent events kept per session")
    p.add_argument("--max-digest", type=int, default=40, help="digest facts kept per session")
    p.add_argument("--max-state-chars", type=int, default=6000, help="hard cap of assembled state text")
    p.add_argument("--session-idle", type=float, default=3600.0, help="idle seconds before a session is dropped")
    args = p.parse_args(argv)
    for name in ("vision_max_side", "vision_image_tokens", "vision_max_width", "vision_max_height"):
        if getattr(args, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be >= 0")
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    t0 = time.perf_counter()
    engine = Engine(args)
    print(json.dumps({"listening": f"http://{args.host}:{args.port}", "startup_s": round(time.perf_counter() - t0, 2),
                      "gguf": Path(args.gguf).name, "threads": args.threads, "depth": args.depth,
                      "n_ctx": args.n_ctx, "vision_gpu": bool(engine.vision_gpu),
                      "vision_exe": Path(engine.exe).name, "vision_build": engine.vision_build,
                      "vision_image_tokens": args.vision_image_tokens,
                      "vision_max_width": args.vision_max_width,
                      "vision_max_height": args.vision_max_height,
                      "vision_frames": args.vision_frames}), flush=True)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
