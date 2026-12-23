"""Long-context probe for APUS-Reflex4-MLX-4bit (bypasses the 4096-token guard).

Builds a synthetic "needle in a haystack" document of ~N tokens, prefills it in
chunks with the stock mlx_lm Qwen4 forward (QSA sparse attention + KV cache),
then greedily decodes a few tokens and reports timings/memory.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path("/Volumes/MOVESPEED/songl/reflex/APUS-Reflex4-MLX-4bit")
sys.path.insert(0, str(ROOT / "runtime"))
sys.dont_write_bytecode = True

import mlx.core as mx
from mlx_runtime import _load
from transformers import AutoTokenizer

NEEDLE = "【特别记录】旧灯塔地下室的保险柜口令是 7341，只有档案管理员知道这个四位数字。"
QUESTION = "\n\n问题：根据上面的文档，旧灯塔地下室的保险柜口令是多少？请只输出四位数字。"
STOP = (248044, 248046)


def log_line(i: int) -> str:
    return (
        f"第{i:05d}号巡检日志：地下洞窟温度稳定在{12 + (i * 7) % 9}摄氏度，"
        f"水位高度{3 + (i * 13) % 6}米，东侧闸门与西侧通风井均无异常，值班员已复核记录。"
    )


def build_content(repeats: int, needle_depth: float) -> str:
    mid = int(repeats * needle_depth)
    head = "\n".join(log_line(i) for i in range(mid))
    tail = "\n".join(log_line(i) for i in range(mid, repeats))
    parts = [p for p in (head, NEEDLE, tail) if p]
    return "\n".join(parts) + QUESTION


def render(tok, content: str) -> list[int]:
    return tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        return_dict=False,
    )


def build_prompt(tok, target: int, needle_depth: float):
    lo, hi = 1, 64
    while len(render(tok, build_content(hi, needle_depth))) < target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if len(render(tok, build_content(mid, needle_depth))) >= target:
            hi = mid
        else:
            lo = mid + 1
    content = build_content(lo, needle_depth)
    ids = render(tok, content)
    return content, ids


def rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--max-new", type=int, default=12)
    p.add_argument("--needle-depth", type=float, default=0.5)
    p.add_argument("--save-ids", type=Path, help="optional .npy path to save token ids")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(
        ROOT / "tokenizer-compat", local_files_only=True, trust_remote_code=False
    )
    t_build = time.perf_counter()
    content, ids = build_prompt(tok, a.tokens, a.needle_depth)
    print(json.dumps({"phase": "prompt", "tokens": len(ids), "needle_char": content.find("7341"), "build_s": round(time.perf_counter() - t_build, 2)}), flush=True)

    t0 = time.perf_counter()
    net = _load(ROOT, None, paged=True)
    print(json.dumps({"phase": "load", "s": round(time.perf_counter() - t0, 2)}), flush=True)

    cache = net.make_cache()
    chunk_times = []
    t_pre_start = time.perf_counter()
    last_h = None
    for start in range(0, len(ids), a.chunk):
        chunk = ids[start : start + a.chunk]
        tc = time.perf_counter()
        h = net.model(mx.array([chunk], dtype=mx.int32), cache=cache)
        mx.eval(h)
        dt = time.perf_counter() - tc
        chunk_times.append(round(dt, 2))
        last_h = h
        done = start + len(chunk)
        if (start // a.chunk) % max(1, (len(ids) // a.chunk) // 8) == 0 or done == len(ids):
            print(json.dumps({"phase": "prefill", "done": done, "total": len(ids), "chunk_s": round(dt, 2), "elapsed_s": round(time.perf_counter() - t_pre_start, 1), "rss_gb": rss_gb()}), flush=True)
    t_prefill = time.perf_counter() - t_pre_start

    # greedy decode from the last prefill hidden state
    t_dec = time.perf_counter()
    cur = mx.argmax(net.lm_head(last_h[:, -1:, :])[0, -1]).item()
    cur = mx.array([[int(cur)]], dtype=mx.int32)
    mx.eval(cur)
    out = []
    tok1 = int(cur.item())
    first_s = time.perf_counter() - t_dec
    if tok1 not in STOP:
        out.append(tok1)
    while len(out) < a.max_new and tok1 not in STOP:
        h = net.model(cur, cache=cache)
        cur = mx.array([[int(mx.argmax(net.lm_head(h[:, -1:, :])[0, -1]).item())]], dtype=mx.int32)
        mx.eval(cur)
        tok1 = int(cur.item())
        if tok1 in STOP:
            break
        out.append(tok1)
    t_decode = time.perf_counter() - t_dec
    text = tok.decode(out, skip_special_tokens=True)
    print(json.dumps({
        "phase": "decode", "tokens": len(out), "decode_s": round(t_decode, 2),
        "first_token_s": round(first_s, 2), "text": text, "answer_ok": "7341" in text,
        "prefill_total_s": round(t_prefill, 2), "chunk_times_s": chunk_times,
        "peak_rss_gb": rss_gb(),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
