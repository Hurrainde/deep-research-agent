import json
import re
from agent import client
from retrieval import search_papers

GRADE_SYSTEM = (
    "你是检索质量评估器。给定一个子问题和检索到的论文列表，判断这些结果是否【足以】回答该子问题。"
    "只输出 JSON：{\"sufficient\": true 或 false, \"better_query\": \"若不足，给一个更精准的英文检索查询；足够则留空\"}。"
)

SUMMARY_SYSTEM = (
    "你是研究子智能体，只调查【一个】子问题，根据给你的检索结果作答。"
    "结论最多 5 条，每条一句话。论文标题必须【照抄检索结果原文】，绝不改写。"
    "只用检索结果里的内容，查不到就直说，绝不编造。"
)

SUMMARY_FORMAT = (
    "把结论整理成 JSON：\n"
    '{"findings": [{"point": "一句话发现", "title": "论文标题（照抄）", "url": "链接"}]}\n'
    "最多 5 条，title 和 url 必须来自检索结果原文，只输出合法 JSON。"
)


def _extract_json(content: str) -> dict:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _grade(subquestion: str, results: str) -> tuple[bool, str]:
    """评估检索结果是否足够；不足则给出更好的查询。"""
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {"role": "system", "content": GRADE_SYSTEM},
            {"role": "user", "content": f"子问题：{subquestion}\n\n检索结果：\n{results}"},
        ],
        response_format={"type": "json_object"},
    )
    try:
        data = _extract_json(resp.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        return True, ""   # 评估器自己出错就当足够，不阻塞主流程
    return bool(data.get("sufficient", True)), (data.get("better_query") or "")


def _crag_retrieve(subquestion: str, max_rounds: int = 2) -> str:
    """Corrective-RAG：检索 → 评估 → 不足则改写查询重试。"""
    query = subquestion
    results = ""
    for r in range(max_rounds):
        results = search_papers(query, k=5)
        sufficient, better = _grade(subquestion, results)
        print(f"  [CRAG 第 {r + 1} 轮] 查询={query!r} → {'足够' if sufficient else '不足，改写重试'}")
        if sufficient or not better:
            break
        query = better          # 修正动作：换更精准的查询再来一轮
    return results


def research(subquestion: str) -> list[dict]:
    """隔离上下文调查一个子问题：CRAG 检索 + 结构化结论。"""
    evidence = _crag_retrieve(subquestion)
    messages = [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": f"子问题：{subquestion}\n\n检索结果：\n{evidence}\n\n{SUMMARY_FORMAT}"},
    ]
    for _ in range(2):          # JSON 容错重试（沿用之前的防御）
        resp = client.chat.completions.create(
            model="deepseek-v4-flash", messages=messages,
            response_format={"type": "json_object"},
        )
        try:
            return _extract_json(resp.choices[0].message.content)["findings"]
        except (json.JSONDecodeError, KeyError, TypeError):
            messages.append(resp.choices[0].message)
            messages.append({"role": "user", "content": "上面不是合法 JSON，请严格只输出合法 JSON。"})
    return []


if __name__ == "__main__":
    import pprint
    pprint.pprint(research("有哪些缓解 RAG 系统幻觉的方法？"))