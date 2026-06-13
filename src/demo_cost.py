import threading
from agent import client, run as single_agent   # 单 agent（P2 路径）
from orchestrator import orchestrate             # 多智能体（P3 路径）

# 给共享 client 的 create 方法套一层来统计 token（仅本测量脚本用）
_orig = client.chat.completions.create
_lock = threading.Lock()
_count = {"tokens": 0, "calls": 0}


def _patched(*args, **kwargs):
    resp = _orig(*args, **kwargs)
    if resp.usage:
        with _lock:
            _count["tokens"] += resp.usage.total_tokens
            _count["calls"] += 1
    return resp


client.chat.completions.create = _patched


def measure(label, fn, question):
    _count["tokens"] = 0
    _count["calls"] = 0
    print(f"\n{'='*60}\n{label}\n{'='*60}")
    fn(question)                       # 只为统计 token，答案不另打印
    return _count["tokens"], _count["calls"]


if __name__ == "__main__":
    q = "对比缓解 RAG 幻觉的几类主流方法，并说明知识图谱在其中起什么作用。"

    s_tok, s_calls = measure("单 agent（P2 路径）", single_agent, q)
    m_tok, m_calls = measure("多智能体编排（P3 路径）", orchestrate, q)

    print(f"\n{'='*60}\n成本对比（同一个复杂问题）\n{'='*60}")
    print(f"单 agent ：{s_calls:>2} 次 LLM 调用，{s_tok:>6} tokens")
    print(f"多智能体 ：{m_calls:>2} 次 LLM 调用，{m_tok:>6} tokens")
    print(f"token 溢价：{m_tok / s_tok:.1f}×")