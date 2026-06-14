import json
from statistics import mean
from agent import client
from retrieval import search_papers

QUESTIONS = [
    "有哪些缓解 RAG 幻觉的方法？",
    "知识图谱如何增强检索？",
    "什么是生成式检索？",
    "多跳问答常用哪些技术？",
    "RAG 和微调在引入外部知识上有何不同？",
    "Agentic RAG 的核心思想是什么？",
]

GEN = "只根据给定的检索资料回答问题，不要使用资料以外的知识。"
FAITH = ("评估【答案】里的说法是否都能被【资料】支持。"
         "只输出 JSON：{\"score\": 0到1的小数}，1=完全有据，0=大量无据。")
RELEV = "评估【答案】是否切题地回答了【问题】。只输出 JSON：{\"score\": 0到1的小数}。"
CTX = "评估【资料】整体与【问题】的相关程度。只输出 JSON：{\"score\": 0到1的小数}。"


def _ask(system, user):
    resp = client.chat.completions.create(
        model="deepseek-v4-flash", temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content


def _score(system, user):
    resp = client.chat.completions.create(
        model="deepseek-v4-flash", temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
    )
    try:
        return float(json.loads(resp.choices[0].message.content)["score"])
    except Exception:
        return 0.0


def evaluate():
    faith, relev, ctx = [], [], []
    for q in QUESTIONS:
        contexts = search_papers(q, k=5)
        ans = _ask(GEN, f"资料：\n{contexts}\n\n问题：{q}")
        faith.append(_score(FAITH, f"问题：{q}\n资料：\n{contexts}\n答案：\n{ans}"))
        relev.append(_score(RELEV, f"问题：{q}\n答案：\n{ans}"))
        ctx.append(_score(CTX, f"问题：{q}\n资料：\n{contexts}"))
        print(f"- {q[:18]}…  忠实={faith[-1]:.2f}  相关={relev[-1]:.2f}  上下文={ctx[-1]:.2f}")

    print("\n" + "=" * 50)
    print(f"忠实度 faithfulness        : {mean(faith):.3f}")
    print(f"答案相关性 answer relevancy : {mean(relev):.3f}")
    print(f"上下文相关性 context relevance: {mean(ctx):.3f}")


if __name__ == "__main__":
    evaluate()