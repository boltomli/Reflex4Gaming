"""Game-side client for the APUS-Reflex4 decision daemon.

The client is deliberately thin: it captures game state through a per-game
adapter, streams compact observations into the daemon's session memory, asks
for one decision at a time, executes the chosen abstract action, and logs
every step. Only abstract actions are decided by the model; real-time input
handling and stall protection stay on the client side.

Run the built-in demo game (no real game needed):
  python scripts/game_client.py --demo --steps 8 --interval 0 --log logs/demo.jsonl

Wire a real game by implementing GameAdapter (see DemoGameAdapter):
  initial_observation() -> list[(kind, text)]   ("event" or "fact")
  decision()            -> {"question", "options", "kind", "option_ids"?}
  execute(selected_id)  -> {"events": [(kind, text), ...], "progress": bool,
                            "done": bool, "snapshot": str}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parent.parent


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
               row_id: str | None = None, timeout: float | None = None) -> dict:
        payload = {"session_id": session_id, "question": question, "options": options, "kind": kind}
        if option_ids is not None:
            payload["option_ids"] = option_ids
        if depth is not None:
            payload["depth"] = depth
        if row_id is not None:
            payload["id"] = row_id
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
# Runner
# --------------------------------------------------------------------------
def run_game(client: DaemonClient, adapter: GameAdapter, *, session_id: str, steps: int,
             depth: int | None, interval: float, log_path: Path | None, warmup: bool,
             stall_threshold: int, decision_timeout: float | None) -> dict:
    t0 = time.perf_counter()
    health = client.health()
    print(f"[game] daemon ok: model={health.get('gguf')} n_ctx={health.get('n_ctx')} "
          f"warmed={health.get('warmed')}", flush=True)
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
    try:
        for step in range(1, steps + 1):
            spec = adapter.decision()
            t1 = time.perf_counter()
            try:
                result = client.decide(session_id, spec["question"], spec["options"],
                                       kind=spec.get("kind", "choice"), option_ids=spec.get("option_ids"),
                                       depth=depth, row_id=f"{session_id}-{step}", timeout=decision_timeout)
            except DaemonError as exc:
                print(f"[game] step {step}: decision failed: {exc}", flush=True)
                break
            latency = time.perf_counter() - t1
            selected = result["selected"]
            selected_label = result.get("selected_label", selected)
            probs = result.get("probs", [])
            confidence = max(probs[-1]) if probs else None
            outcome = adapter.execute(selected)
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
            records.append(rec)
            if log is not None:
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
            print(f"[game] step {step}: picked [{selected_label}] conf={rec['confidence']} "
                  f"latency={latency:.2f}s progress={rec['progress']} snapshot={rec['snapshot']}"
                  + (" STALL" if stalled else ""), flush=True)
            if outcome.get("done"):
                print("[game] task complete", flush=True)
                break
            if interval > 0:
                time.sleep(interval)
    finally:
        if log is not None:
            log.close()
        adapter.close()
    return {"steps": len(records), "done": bool(outcome.get("done")), "elapsed_s": round(time.perf_counter() - t0, 2),
            "records": records}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="APUS-Reflex4 game client")
    p.add_argument("--url", default="http://127.0.0.1:8765")
    p.add_argument("--session", default="demo")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--depth", type=int, choices=(1, 2, 3), default=None)
    p.add_argument("--interval", type=float, default=0.0, help="pause between steps in seconds")
    p.add_argument("--timeout", type=float, default=180.0, help="per-decision HTTP timeout")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--stall-threshold", type=int, default=2)
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--log", type=Path, default=ROOT / "logs" / "demo_run.jsonl")
    p.add_argument("--demo", action="store_true", help="run the built-in castle demo adapter")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if not args.demo:
        p.error("only the built-in --demo adapter is bundled; implement GameAdapter for a real game")
    client = DaemonClient(args.url, timeout=args.timeout, retries=args.retries)
    summary = run_game(client, DemoGameAdapter(), session_id=args.session, steps=args.steps,
                       depth=args.depth, interval=args.interval, log_path=args.log,
                       warmup=not args.no_warmup, stall_threshold=args.stall_threshold,
                       decision_timeout=args.timeout)
    print(json.dumps({"steps": summary["steps"], "done": summary["done"], "elapsed_s": summary["elapsed_s"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
