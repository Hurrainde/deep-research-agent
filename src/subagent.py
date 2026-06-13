import json
import re
from agent import client, tools, available

SUBAGENT_SYSTEM = (
    "你是研究子智能体，只调查【一个】子问题。先用检索工具收集证据，再给结论。"
    "结论最多 5 条，每条一句话。引用时论文标题必须【照抄检索结果原文】，绝不改写润色。"
    "只报告检索到的内容，查不到就直说，绝不编造。"
)

FORMAT_INSTRUCTION = (
    "现在把调查整理成 JSON：\n"
    '{"findings": [{"point": "一句话发现", "title": "论文标题（照抄检索结果，禁止改写）", "url": "链接"}]}\n'
    "最多 5 条，title 和 url 必须来自上面的检索结果原文，只输出合法 JSON。"
)


def _extract_json(content: str) -> dict:
    """尽量解析出 JSON 对象（容忍前后多余文字或代码围栏）。"""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            return json.loads(m.group(0))   # 仍可能抛错，交给上层兜底
        raise


def research(subquestion: str, max_steps: int = 4) -> list[dict]:
    """隔离上下文调查一个子问题，返回结构化结论 [{point,title,url}]。"""
    messages = [
        {"role": "system", "content": SUBAGENT_SYSTEM},
        {"role": "user", "content": subquestion},
    ]
    for _ in range(max_steps):
        resp = client.chat.completions.create(model="deepseek-v4-flash", messages=messages, tools=tools)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            break
        for call in msg.tool_calls:
            fn = available[call.function.name]
            args = json.loads(call.function.arguments)
            result = fn(**args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # 最后一步：整理成结构化 JSON。LLM 的 JSON 不保证合法，所以防御性解析 + 重试 + 兜底
    messages.append({"role": "user", "content": FORMAT_INSTRUCTION})
    for _ in range(2):
        resp = client.chat.completions.create(
            model="deepseek-v4-flash", messages=messages,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        try:
            return _extract_json(content)["findings"]
        except (json.JSONDecodeError, KeyError, TypeError):
            messages.append(resp.choices[0].message)
            messages.append({"role": "user", "content": "上面不是合法 JSON，请严格只输出合法 JSON，字符串内的引号要转义。"})
    return []   # 两次都失败：优雅降级，不拖垮整体


if __name__ == "__main__":
    import pprint
    pprint.pprint(research("有哪些缓解 RAG 系统幻觉的方法？"))