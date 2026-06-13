from agent import client, run as single_agent   # 单 agent（便宜路径）
from orchestrator import orchestrate             # 多智能体（贵路径）

ROUTE_SYSTEM = (
    "判断用户问题的复杂度，只输出一个词：\n"
    "- simple：单一、具体，查几篇论文就能答（如某方法是什么、有没有做某事的论文）。\n"
    "- complex：多侧面，需要对比/综述/拆成多个子问题（如对比几类方法、梳理某领域全貌）。\n"
    "只输出 simple 或 complex，不要任何其它文字。"
)


def route(question: str) -> str:
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {"role": "system", "content": ROUTE_SYSTEM},
            {"role": "user", "content": question},
        ],
    )
    kind = resp.choices[0].message.content.strip().lower()
    return "complex" if "complex" in kind else "simple"   # 拿不准就走便宜路径


def answer(question: str) -> str:
    kind = route(question)
    print(f"[路由判断：{kind}]")
    if kind == "complex":
        return orchestrate(question)
    return single_agent(question)


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "知识图谱在 RAG 里起什么作用？"
    print("\n" + "=" * 60)
    print(answer(q))