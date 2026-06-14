import json
import time
import threading
import contextlib
from agent import client

TRACE_FILE = "data/traces.jsonl"

_lock = threading.Lock()
_tokens = {"n": 0}

# 给共享 client 套一层，累计 token（可观测的基础）
_orig = client.chat.completions.create


def _patched(*args, **kwargs):
    resp = _orig(*args, **kwargs)
    if resp.usage:
        with _lock:
            _tokens["n"] += resp.usage.total_tokens
    return resp


client.chat.completions.create = _patched


@contextlib.contextmanager
def trace(question: str, route: str):
    """记录一次查询的 路由 / 耗时 / token 到 traces.jsonl。"""
    start_t = time.perf_counter()
    start_tok = _tokens["n"]
    record = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "route": route,
    }
    try:
        yield record
    finally:
        record["latency_sec"] = round(time.perf_counter() - start_t, 1)
        record["tokens"] = _tokens["n"] - start_tok
        with open(TRACE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[trace] route={record['route']} 耗时={record['latency_sec']}s tokens={record['tokens']}")