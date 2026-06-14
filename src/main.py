from tracing import trace
from agent import client, run as single_agent
from orchestrator import orchestrate
from memory import recall, curate

ROUTE_SYSTEM = (
    "判断用户问题的复杂度，只输出一个词：\n"
    "- simple：单一、具体，查几篇论文就能答。\n"
    "- complex：多侧面，需要对比/综述/拆成多个子问题。\n"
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
    return "complex" if "complex" in resp.choices[0].message.content.strip().lower() else "simple"

def answer(question: str) -> str:
    # 答前：召回相关的过往研究
    past = recall(question)
    if past:
        print("[召回到相关记忆，注入上下文]")
    q = question if not past else (
        f"{question}\n\n（以下是可参考的过往研究，仅作背景、按需引用）：\n{past}"
    )

    kind = route(question)                       # 复杂度按原问题判断
    print(f"[路由判断：{kind}]")
    result = orchestrate(q) if kind == "complex" else single_agent(q)

    # 答后：记住这一轮
    with trace(question, kind) as rec:
        rec["memory_recalled"] = bool(past)
        result = orchestrate(q) if kind == "complex" else single_agent(q)
        rec["answer_len"] = len(result)
        curate(question, result)
    return result


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "知识图谱在 RAG 里起什么作用？"
    print("\n" + "=" * 60)
    print(answer(q))