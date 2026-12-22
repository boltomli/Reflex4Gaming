"""Game-side client for the APUS-Reflex4 decision daemon.

The client is deliberately thin: it captures game state through a per-game
adapter, streams compact observations into the daemon's session memory, asks
for one decision at a time, executes the chosen abstract action, and logs
every step. Only abstract actions are decided by the model; real-time input
handling and stall protection stay on the client side.

Run the built-in demo game (no real game needed):
  python scripts/game_client.py --demo --steps 8 --interval 0 --log logs/demo.jsonl

Control a real Windows game window (find/focus window, capture a frame, send it
to the daemon, execute the chosen keyboard/mouse action; Ctrl+F12 stops):
  python scripts/game_client.py --process-name Game.exe --game generic --steps 0

Wire a real game by implementing GameAdapter (see DemoGameAdapter and
WindowGameAdapter):
  initial_observation() -> list[(kind, text)]   ("event" or "fact")
  decision()            -> {"question", "options", "kind", "option_ids"?,
                            optional "frame_b64" or "frames_b64"}
  execute(selected_id)  -> {"events": [(kind, text), ...], "progress": bool,
                            "done": bool, "snapshot": str}
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ACTIONS_CONFIG = ROOT / "scripts" / "game_actions.json"


# --------------------------------------------------------------------------
# HTTP transport
# --------------------------------------------------------------------------
class DaemonError(RuntimeError):
    pass


class DaemonClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8765", timeout: float = 180.0,
                 retries: int = 2, backoff: float = 0.5):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff

    def _request(self, method: str, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        last = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:300]
                last = DaemonError(f"HTTP {exc.code} on {path}: {body}")
                if exc.code in (409, 429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(self.backoff * (2 ** attempt))
                    continue
                raise last from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = DaemonError(f"cannot reach daemon at {self.base}: {exc}")
                if attempt < self.retries:
                    time.sleep(self.backoff * (2 ** attempt))
                    continue
                raise last from None
        raise last

    def health(self) -> dict:
        return self._request("GET", "/health", timeout=10)

    def warmup(self, timeout: float = 600.0) -> dict:
        return self._request("POST", "/warmup", {}, timeout=timeout)

    def reset(self, session_id: str) -> dict:
        return self._request("POST", "/session/reset", {"session_id": session_id})

    def observe(self, session_id: str, text: str, kind: str = "event") -> dict:
        return self._request("POST", "/session/observe", {"session_id": session_id, "text": text, "kind": kind})

    def set_digest(self, session_id: str, lines: list[str]) -> dict:
        return self._request("POST", "/session/observe", {"session_id": session_id, "digest": lines})

    def session_state(self, session_id: str) -> dict:
        return self._request("POST", "/session/state", {"session_id": session_id})

    def decide(self, session_id: str, question: str, options: list, kind: str = "choice",
               option_ids: list | None = None, depth: int | None = None,
               row_id: str | None = None, timeout: float | None = None,
               frame_b64: str | None = None, frames_b64: list | None = None) -> dict:
        payload = {"session_id": session_id, "question": question, "options": options, "kind": kind}
        if option_ids is not None:
            payload["option_ids"] = option_ids
        if depth is not None:
            payload["depth"] = depth
        if row_id is not None:
            payload["id"] = row_id
        if frame_b64 is not None:
            payload["frame_b64"] = frame_b64
        if frames_b64 is not None:
            payload["frames_b64"] = frames_b64
        return self._request("POST", "/session/decide", payload, timeout=timeout)


# --------------------------------------------------------------------------
# Game adapter contract + demo game
# --------------------------------------------------------------------------
class GameAdapter(Protocol):
    def initial_observation(self) -> list[tuple[str, str]]: ...
    def decision(self) -> dict: ...
    def execute(self, selected: str) -> dict: ...
    def close(self) -> None: ...


class DemoGameAdapter:
    """Tiny deterministic 'castle' game used to exercise the client loop.

    The real-time/reflex part (movement, UI input) is assumed to live inside
    the adapter; the model only chooses among abstract options.
    """

    def __init__(self):
        self.room = "entrance"
        self.has_key = False
        self.steps = 0
        self.done = False

    def _snapshot(self) -> str:
        return f"{self.room}|key={int(self.has_key)}"

    def initial_observation(self):
        return [
            ("fact", "目标：进入城堡宝库并拿到宝石。"),
            ("event", "你站在城堡入口，通往大厅的大门没有上锁。"),
        ]

    def decision(self) -> dict:
        if self.room == "entrance":
            return {"question": "根据当前处境，下一步最合适的行动是什么？",
                    "options": ["推开大门进入大厅", "原地等待", "离开城堡"], "kind": "choice"}
        if self.room == "hall":
            if not self.has_key:
                return {"question": "根据当前处境，下一步最合适的行动是什么？",
                        "options": ["拿起桌上的铜钥匙", "直接去开锁着的宝库门", "回到城堡入口"], "kind": "choice"}
            return {"question": "根据当前处境，下一步最合适的行动是什么？",
                    "options": ["用铜钥匙打开宝库门", "回到城堡入口", "原地等待"], "kind": "choice"}
        if self.room == "vault":
            return {"question": "根据当前处境，下一步最合适的行动是什么？",
                    "options": ["拿走宝石", "离开宝库"], "kind": "choice"}
        raise RuntimeError("unknown room")

    def execute(self, selected: str) -> dict:
        self.steps += 1
        before = self._snapshot()
        events = []
        if self.room == "entrance":
            if selected == "0":
                self.room = "hall"
                events.append(("event", "你推开大门走进大厅：桌上放着一把铜钥匙，北侧有一扇锁着的宝库门。"))
            elif selected == "1":
                events.append(("event", "你在入口等了一会儿，什么也没有发生。"))
            else:
                events.append(("event", "你转身离开，但任务还没有完成，只好又回到入口。"))
        elif self.room == "hall":
            if not self.has_key:
                if selected == "0":
                    self.has_key = True
                    events.append(("event", "你拿起了铜钥匙，现在手里有钥匙了。"))
                elif selected == "1":
                    events.append(("event", "你试着推宝库门，但门锁着，需要钥匙。"))
                else:
                    self.room = "entrance"
                    events.append(("event", "你回到入口，大厅的门还开着。"))
            else:
                if selected == "0":
                    self.room = "vault"
                    events.append(("event", "你用铜钥匙打开了宝库门，走了进去：宝石就在台子上。"))
                elif selected == "1":
                    self.room = "entrance"
                    events.append(("event", "你回到入口，大厅的门还开着。"))
                else:
                    events.append(("event", "你在原地等了一会儿，什么也没有发生。"))
        elif self.room == "vault":
            if selected == "0":
                self.done = True
                events.append(("event", "你拿走了宝石，任务完成。"))
            else:
                self.room = "hall"
                events.append(("event", "你离开宝库回到大厅。"))
        after = self._snapshot()
        return {"events": events, "progress": before != after, "done": self.done, "snapshot": after}

    def close(self):
        pass


class StallGuard:
    """Detect a stuck loop: identical snapshots and no progress for N steps."""

    def __init__(self, threshold: int = 2):
        self.threshold = threshold
        self.streak = 0
        self.last = None

    def update(self, snapshot: str, progress: bool) -> bool:
        if progress or snapshot != self.last:
            self.streak = 0
        else:
            self.streak += 1
        self.last = snapshot
        return self.streak >= self.threshold


# --------------------------------------------------------------------------
# Real Windows game: configured actions + window capture/input adapter
# --------------------------------------------------------------------------
class GameConfigError(ValueError):
    pass


def load_game_config(path: Path, game: str | None = None) -> dict:
    """Load actions/question/state, optionally from a named game profile."""
    path = Path(path)
    if not path.is_file():
        raise GameConfigError(f"game config not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise GameConfigError(f"game config is not valid JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GameConfigError(f"game config must be a JSON object: {path}")
    profile = {}
    if game:
        games = data.get("games") or {}
        if not isinstance(games, dict) or game not in games:
            raise GameConfigError(f"game profile {game!r} not found in {path}")
        profile = games[game]
        if not isinstance(profile, dict):
            raise GameConfigError(f"game profile {game!r} must be a JSON object")
    actions = profile.get("actions", data.get("actions"))
    if not isinstance(actions, list) or not 2 <= len(actions) <= 255:
        raise GameConfigError("game config needs an 'actions' list with 2..255 entries")
    normalized = []
    labels = set()
    for index, item in enumerate(actions):
        if not isinstance(item, dict):
            raise GameConfigError(f"action {index} must be a JSON object")
        label = item.get("label")
        if not isinstance(label, str) or not label.strip():
            raise GameConfigError(f"action {index} needs a non-empty 'label'")
        label = label.strip()
        if label in labels:
            raise GameConfigError(f"duplicate action label: {label!r}")
        labels.add(label)
        spec = {k: v for k, v in item.items() if k != "label"}
        if not spec:
            raise GameConfigError(f"action {index} ({label!r}) has no input fields")
        normalized.append({"label": label, **spec})
    question = profile.get("question", data.get("question"))
    state = profile.get("state", data.get("state"))
    process = profile.get("process_name", data.get("process_name"))
    if not isinstance(question, str) or not question.strip():
        raise GameConfigError("game config needs a non-empty 'question'")
    if not isinstance(state, str) or not state.strip():
        raise GameConfigError("game config needs a non-empty 'state'")
    if process is not None and (not isinstance(process, str) or not process.strip()):
        raise GameConfigError("process_name must be a non-empty string or null")
    return {"question": question.strip(), "state": state.strip(),
            "process_name": process, "actions": normalized}


class WindowGameAdapter:
    """GameAdapter that captures a real Windows window and runs bound inputs.

    The model sees the captured frame plus the configured option labels and
    picks one label; the adapter maps that option index to its configured
    keyboard/mouse action and injects it into the focused game window.
    """

    def __init__(self, *, actions: list[dict], question: str, state: str,
                 window_id: int | None = None, process_name: str | None = None,
                 window_title: str | None = None, frames: int = 1,
                 frame_interval_ms: float = 200.0, capture_region: str = "client",
                 capture_method: str = "screen", jpeg_quality: int = 0,
                 dry_run: bool = False, stop_event: threading.Event | None = None):
        import windows_game as wg
        wg.enable_dpi_awareness()
        self.wg = wg
        self.actions = actions
        self.question = question
        self.state = state
        self.requested_window_id = window_id
        self.process_name = process_name
        self.window_title = window_title
        self.frames = frames
        self.frame_interval_ms = frame_interval_ms
        self.capture_region = capture_region
        self.capture_method = capture_method
        self.jpeg_quality = jpeg_quality
        self.dry_run = dry_run
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.input = wg.NativeInput()
        self.hwnd: int | None = None
        self.window = None
        self.steps = 0
        self.last_frame_meta: dict | None = None
        self.last_frame_image = None

    def attach(self):
        wg = self.wg
        if self.requested_window_id is not None:
            if not wg.iwindow(self.requested_window_id):
                raise RuntimeError(f"window {self.requested_window_id:#x} is not open")
            matches = [w for w in wg.list_windows(include_untitled=True)
                       if w.hwnd == self.requested_window_id]
            if not matches:
                hwnd = self.requested_window_id
                self.window = wg.WindowInfo(hwnd, 0, "", wg.window_title(hwnd), wg.client_rect(hwnd))
            else:
                self.window = matches[0]
            self.hwnd = self.requested_window_id
        else:
            if self.process_name:
                matches = wg.find_windows(process_name=self.process_name,
                                          title=self.window_title)
            elif self.window_title:
                matches = wg.find_windows(title=self.window_title)
            else:
                foreground = wg.foreground_window()
                if not foreground:
                    raise RuntimeError("no foreground window; pass --process-name or --window-title")
                matches = [w for w in wg.list_windows(include_untitled=True)
                           if w.hwnd == foreground]
                if not matches:
                    raise RuntimeError("could not inspect the foreground window; pass --process-name")
            if not matches:
                query = " ".join(part for part in (
                    f"process={self.process_name!r}" if self.process_name else "",
                    f"title~{self.window_title!r}" if self.window_title else "") if part)
                raise RuntimeError(f"no visible window matched ({query or 'foreground'})")
            if len({m.hwnd for m in matches}) > 1:
                listing = "; ".join(f"{m.hwnd:#x} {m.process} {m.title!r}" for m in matches[:8])
                raise RuntimeError(f"multiple windows matched ({len(matches)}): {listing}; "
                                   "pass --window-id to choose one (see --list-windows)")
            self.window = matches[0]
            self.hwnd = matches[0].hwnd
        print(f"[game] attached window hwnd={self.hwnd:#x} pid={self.window.pid} "
              f"process={self.window.process!r} title={self.window.title!r} "
              f"client={self.window.client}", flush=True)
        return self.window

    def ensure_focus(self) -> None:
        wg = self.wg
        if not self.hwnd or not wg.iwindow(self.hwnd):
            raise RuntimeError("the selected game window has closed")
        if wg.foreground_window() == self.hwnd:
            return
        if wg.activate_window(self.hwnd, wait_seconds=2.0, stop_event=self.stop_event):
            return
        print("[game] could not focus the game automatically; switch to it within 10s "
              "with Alt+Tab or a click. (Ctrl+F12 stops)", flush=True)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if self.stop_event.is_set():
                raise wg.StopRequested("stop requested")
            if not wg.iwindow(self.hwnd):
                raise RuntimeError("the selected game window has closed")
            if wg.foreground_window() == self.hwnd:
                print("[game] focus restored", flush=True)
                return
            time.sleep(0.05)
        raise RuntimeError("could not focus the game window within 10 seconds")

    def _capture_frames(self):
        wg = self.wg
        frames = []
        for index in range(self.frames):
            frames.append(wg.capture_frame(self.hwnd, region=self.capture_region,
                                           method=self.capture_method))
            if index + 1 < self.frames:
                wg.sleep_interruptible(self.frame_interval_ms / 1000.0, self.stop_event)
        return frames

    def _encode_frame(self, frame) -> str:
        buf = io.BytesIO()
        if self.jpeg_quality and self.jpeg_quality > 0:
            frame.image.save(buf, format="JPEG", quality=int(self.jpeg_quality))
        else:
            frame.image.save(buf, format="PNG", compress_level=3)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def initial_observation(self):
        return [("fact", self.state)]

    def decision(self) -> dict:
        self.ensure_focus()
        frames = self._capture_frames()
        metas = [{"size": list(frame.image.size), "rect": list(frame.rect),
                  "method": frame.method} for frame in frames]
        self.last_frame_meta = {"frames": metas, "rect": metas[0]["rect"],
                                "size": metas[0]["size"]}
        self.last_frame_image = frames[0].image
        payload = {"question": self.question,
                   "options": [action["label"] for action in self.actions],
                   "kind": "choice"}
        if len(frames) == 1:
            payload["frame_b64"] = self._encode_frame(frames[0])
        else:
            payload["frames_b64"] = [self._encode_frame(frame) for frame in frames]
        return payload

    def execute(self, selected: str) -> dict:
        self.steps += 1
        labels = [action["label"] for action in self.actions]
        index = None
        try:
            candidate = int(selected)
            if 0 <= candidate < len(self.actions):
                index = candidate
        except (TypeError, ValueError):
            pass
        if index is None and selected in labels:
            index = labels.index(selected)
        if index is None:
            raise RuntimeError(f"selected option {selected!r} has no bound action")
        bound = self.actions[index]
        spec = {key: value for key, value in bound.items() if key != "label"}
        meta = self.last_frame_meta or {}
        rect = tuple(meta["rect"]) if meta.get("rect") else None
        note = ""
        if self.dry_run:
            note = " (dry-run: input skipped)"
        else:
            self.ensure_focus()
            wg = self.wg
            hwnd = self.hwnd

            def focus_ok() -> bool:
                return bool(hwnd) and wg.iwindow(hwnd) and wg.foreground_window() == hwnd

            wg.execute_action(spec, input_ctrl=self.input, frame_rect=rect,
                              pointer_scale=wg.pointer_input_scale(hwnd),
                              stop_event=self.stop_event, focus_check=focus_ok)
        snapshot = ""
        if self.last_frame_image is not None:
            try:
                thumb = self.last_frame_image.resize((16, 9))
                snapshot = hashlib.sha256(thumb.tobytes()).hexdigest()[:16]
            except Exception:
                snapshot = ""
        return {"events": [("event", f"执行了动作「{bound['label']}」{note}")],
                "progress": False, "done": False,
                "snapshot": snapshot or f"step-{self.steps}",
                "action": bound["label"]}

    def close(self) -> None:
        try:
            self.input.release_all()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def run_game(client: DaemonClient, adapter: GameAdapter, *, session_id: str, steps: int,
             depth: int | None, interval: float, log_path: Path | None, warmup: bool,
             stall_threshold: int, decision_timeout: float | None,
             stop_event: threading.Event | None = None) -> dict:
    t0 = time.perf_counter()
    health = client.health()
    vision_cfg = {key: health[key] for key in
                  ("vision_gpu", "vision_build", "vision_image_tokens", "vision_max_width",
                   "vision_max_height", "vision_frames")
                  if key in health}
    print(f"[game] daemon ok: model={health.get('gguf')} n_ctx={health.get('n_ctx')} "
          f"warmed={health.get('warmed')}", flush=True)
    if vision_cfg:
        print(f"[game] server vision: {json.dumps(vision_cfg, ensure_ascii=False)}", flush=True)
    if warmup and not health.get("warmed"):
        info = client.warmup()
        print(f"[game] warmup took {info.get('ms', 0):.0f} ms", flush=True)
    client.reset(session_id)
    for kind, text in adapter.initial_observation():
        client.observe(session_id, text, kind)

    guard = StallGuard(stall_threshold)
    log = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = log_path.open("w", encoding="utf-8")
    records = []
    outcome = {"progress": False, "done": False, "snapshot": ""}
    total_steps = steps if steps > 0 else 10**12
    try:
        for step in range(1, total_steps + 1):
            if stop_event is not None and stop_event.is_set():
                print("[game] stopped", flush=True)
                break
            try:
                spec = adapter.decision()
            except KeyboardInterrupt:
                print("[game] stopped", flush=True)
                break
            frame_b64 = spec.get("frame_b64")
            frames_b64 = spec.get("frames_b64")
            frame_count = len(frames_b64) if frames_b64 else (1 if frame_b64 else 0)
            server_frames = health.get("vision_frames")
            if frame_count and server_frames is not None and frame_count > int(server_frames):
                print(f"[game] step {step}: request has {frame_count} frame(s) but the server allows "
                      f"{server_frames}; start apus_daemon.py with --vision-frames {frame_count}", flush=True)
                break
            t1 = time.perf_counter()
            try:
                result = client.decide(session_id, spec["question"], spec["options"],
                                       kind=spec.get("kind", "choice"),
                                       option_ids=spec.get("option_ids"),
                                       depth=depth, row_id=f"{session_id}-{step}",
                                       timeout=decision_timeout,
                                       frame_b64=frame_b64, frames_b64=frames_b64)
            except DaemonError as exc:
                print(f"[game] step {step}: decision failed: {exc}", flush=True)
                break
            latency = time.perf_counter() - t1
            selected = result["selected"]
            selected_label = result.get("selected_label", selected)
            probs = result.get("probs", [])
            confidence = max(probs[-1]) if probs else None
            try:
                outcome = adapter.execute(selected)
            except KeyboardInterrupt:
                print("[game] stopped", flush=True)
                break
            except Exception as exc:
                print(f"[game] step {step}: action failed: {exc}", flush=True)
                break
            for kind, text in outcome.get("events", []):
                client.observe(session_id, text, kind)
            stalled = guard.update(outcome.get("snapshot", ""), bool(outcome.get("progress")))
            if stalled:
                client.observe(session_id, "注意：最近连续几次行动后局面没有任何变化，说明当前做法无效，请改用其他选项。", "fact")
            rec = {
                "step": step, "question": spec["question"], "options": spec["options"],
                "selected": selected, "selected_label": selected_label,
                "confidence": None if confidence is None else round(confidence, 4),
                "latency_s": round(latency, 2), "forward_ms": result.get("timing_ms", {}).get("forward"),
                "session": result.get("session"), "stalled": stalled,
                "progress": bool(outcome.get("progress")), "snapshot": outcome.get("snapshot", ""),
                "events": [t for _, t in outcome.get("events", [])],
            }
            if result.get("vision") is not None:
                rec["vision"] = result["vision"]
            records.append(rec)
            if log is not None:
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
            vision_note = ""
            if rec.get("vision"):
                vision = rec["vision"]
                sizes = "x".join(str(v) for v in vision.get("frame_sizes", [[]])[0]) if vision.get("frame_sizes") else "?"
                vision_note = f" vision={sizes} img_tokens={vision.get('image_tokens')}"
            print(f"[game] step {step}: picked [{selected_label}] conf={rec['confidence']} "
                  f"latency={latency:.2f}s progress={rec['progress']} snapshot={rec['snapshot']}"
                  + vision_note + (" STALL" if stalled else ""), flush=True)
            if outcome.get("done"):
                print("[game] task complete", flush=True)
                break
            if interval > 0:
                deadline = time.monotonic() + interval
                while time.monotonic() < deadline:
                    if stop_event is not None and stop_event.is_set():
                        break
                    time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    finally:
        if log is not None:
            log.close()
        adapter.close()
    return {"steps": len(records), "done": bool(outcome.get("done")), "elapsed_s": round(time.perf_counter() - t0, 2),
            "records": records}


def _parse_window_id(text: str) -> int:
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a window id: {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("a window id must be positive")
    return value


def _countdown(seconds: float, stop_event: threading.Event) -> None:
    deadline = time.monotonic() + max(0.0, float(seconds))
    shown = None
    while True:
        if stop_event.is_set():
            raise KeyboardInterrupt
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        count = int(remaining + 0.999)
        if count != shown:
            shown = count
            print(f"[game] starting in {count}s — switch to the game window "
                  "(Ctrl+F12 stops)", flush=True)
        if stop_event.wait(min(0.2, remaining)):
            raise KeyboardInterrupt


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="APUS-Reflex4 game client")
    p.add_argument("--url", default="http://127.0.0.1:8765")
    p.add_argument("--session", default=None)
    p.add_argument("--steps", type=int, default=8,
                   help="number of decisions to run; 0 runs until Ctrl+F12 / Ctrl+C")
    p.add_argument("--depth", type=int, choices=(1, 2, 3), default=None)
    p.add_argument("--interval", type=float, default=0.0, help="pause between steps in seconds")
    p.add_argument("--timeout", type=float, default=180.0, help="per-decision HTTP timeout")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--stall-threshold", type=int, default=2)
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--log", type=Path, default=None,
                   help="step JSONL path (default logs/demo_run.jsonl or logs/game_run.jsonl)")
    p.add_argument("--demo", action="store_true", help="run the built-in castle demo adapter")
    # real game window options
    p.add_argument("--game-config", type=Path, default=DEFAULT_ACTIONS_CONFIG,
                   help="JSON file with actions/question/state (default scripts/game_actions.json)")
    p.add_argument("--game", default=None,
                   help="profile name under 'games' in the game config")
    p.add_argument("--process-name", default=None,
                   help="game executable name used to find/focus its window (e.g. Game.exe)")
    p.add_argument("--window-title", default=None,
                   help="substring of the window title used to find/focus it")
    p.add_argument("--window-id", type=_parse_window_id, default=None,
                   help="exact window handle (HWND, decimal or 0x hex)")
    p.add_argument("--list-windows", action="store_true",
                   help="list visible windows matching the filters and exit")
    p.add_argument("--capture-region", choices=("client", "window", "monitor"), default="client",
                   help="part of the game window to capture (default: client area)")
    p.add_argument("--capture-method", choices=("screen", "print"), default="screen",
                   help="screen: GDI BitBlt of the composited screen; print: PrintWindow")
    p.add_argument("--frames", type=int, choices=(1, 6), default=1,
                   help="frames sent per decision (default 1; 6 needs daemon --vision-frames 6)")
    p.add_argument("--frame-interval-ms", type=float, default=200.0,
                   help="delay between the six frames when --frames 6")
    p.add_argument("--jpeg-quality", type=int, default=0,
                   help="encode frames as JPEG with this quality (0 = lossless PNG)")
    p.add_argument("--dry-run", action="store_true",
                   help="capture and decide, but do not inject keyboard/mouse input")
    p.add_argument("--start-delay", type=float, default=5.0,
                   help="seconds before focusing/controlling the game window (default 5)")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if args.list_windows:
        import windows_game as wg
        wg.enable_dpi_awareness()
        if args.process_name or args.window_title:
            windows = wg.find_windows(process_name=args.process_name, title=args.window_title)
        else:
            windows = wg.list_windows()
        for info in windows:
            size = (f"{info.client[2] - info.client[0]}x{info.client[3] - info.client[1]}"
                    if info.client else "-")
            print(f"{info.hwnd:#x}\t{info.pid}\t{info.process}\t{size}\t{info.title}")
        return 0

    if args.demo:
        log_path = args.log or ROOT / "logs" / "demo_run.jsonl"
        client = DaemonClient(args.url, timeout=args.timeout, retries=args.retries)
        summary = run_game(client, DemoGameAdapter(), session_id=args.session or "demo",
                           steps=args.steps, depth=args.depth, interval=args.interval,
                           log_path=log_path, warmup=not args.no_warmup,
                           stall_threshold=args.stall_threshold,
                           decision_timeout=args.timeout)
    else:
        from windows_game import StopHotkey, StopRequested
        config = load_game_config(args.game_config, args.game)
        process_name = args.process_name if args.process_name is not None else config.get("process_name")
        log_path = args.log or ROOT / "logs" / "game_run.jsonl"
        hotkey = StopHotkey().start()
        stop_event = hotkey.event
        adapter = WindowGameAdapter(
            actions=config["actions"], question=config["question"], state=config["state"],
            window_id=args.window_id, process_name=process_name,
            window_title=args.window_title, frames=args.frames,
            frame_interval_ms=args.frame_interval_ms, capture_region=args.capture_region,
            capture_method=args.capture_method, jpeg_quality=args.jpeg_quality,
            dry_run=args.dry_run, stop_event=stop_event)
        try:
            adapter.attach()
            _countdown(args.start_delay, stop_event)
            adapter.ensure_focus()
            client = DaemonClient(args.url, timeout=args.timeout, retries=args.retries)
            summary = run_game(client, adapter, session_id=args.session or "game",
                               steps=args.steps, depth=args.depth, interval=args.interval,
                               log_path=log_path, warmup=not args.no_warmup,
                               stall_threshold=args.stall_threshold,
                               decision_timeout=args.timeout, stop_event=stop_event)
        except (StopRequested, KeyboardInterrupt):
            print("[game] stopped", flush=True)
            summary = {"steps": 0, "done": False, "elapsed_s": 0.0, "records": []}
        finally:
            adapter.close()
            hotkey.stop()
    print(json.dumps({"steps": summary["steps"], "done": summary["done"], "elapsed_s": summary["elapsed_s"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
