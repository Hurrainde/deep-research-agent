from statistics import mean
from eval import QUESTIONS, GEN, FAITH, RELEV, CTX, _ask, _score
from retrieval import search_papers
from subagent import _crag_retrieve


def _eval_path(retrieve):
    """给定一个检索函数，跑一遍三项指标，返回 (忠实, 相关, 上下文) 三个平均分。"""
    faith, relev, ctx = [], [], []
    for q in QUESTIONS:
        contexts = retrieve(q)
        ans = _ask(GEN, f"资料：\n{contexts}\n\n问题：{q}")
        faith.append(_score(FAITH, f"问题：{q}\n资料：\n{contexts}\n答案：\n{ans}"))
        relev.append(_score(RELEV, f"问题：{q}\n答案：\n{ans}"))
        ctx.append(_score(CTX, f"问题：{q}\n资料：\n{contexts}"))
    return mean(faith), mean(relev), mean(ctx)


if __name__ == "__main__":
    print("=== 基线：朴素 search_papers (k=5) ===")
    base = _eval_path(lambda q: search_papers(q, k=5))

    print("\n=== CRAG：检索 → 评估 → 改写重试 ===")
    crag = _eval_path(_crag_retrieve)

    print("\n" + "=" * 40)
    print("指标            基线  →  CRAG")
    print(f"忠实度          {base[0]:.3f}  →  {crag[0]:.3f}")
    print(f"答案相关性      {base[1]:.3f}  →  {crag[1]:.3f}")
    print(f"上下文相关性    {base[2]:.3f}  →  {crag[2]:.3f}")