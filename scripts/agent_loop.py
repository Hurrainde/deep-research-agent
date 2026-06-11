import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)


# 1) 一个工具：现在是占位，P1 换成真实检索 ----------------------
def search_papers(query: str) -> str:
    # TODO(P1): 这里换成真正的向量检索 / GraphRAG
    return f"[占位] 关于 '{query}' 找到 2 篇论文：A《...》、B《...》（P1 会换成真实结果）"


# 告诉模型有这么个工具、怎么调（function calling 的 schema）
tools = [{
    "type": "function",
    "function": {
        "name": "search_papers",
        "description": "在论文库里检索与查询词相关的论文",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词"},
            },
            "required": ["query"],
        },
    },
}]
available = {"search_papers": search_papers}


# 2) agent loop：模型决定调工具 → 执行 → 塞回结果 → 再问，直到给出最终答案 ----
def run(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    while True:
        resp = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=messages,
            tools=tools,
        )
        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:          # 模型不再调工具 = 已给出最终答案
            return msg.content

        for call in msg.tool_calls:     # 模型要调工具：逐个执行
            fn = available[call.function.name]
            args = json.loads(call.function.arguments)
            result = fn(**args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })


if __name__ == "__main__":
    print(run("帮我查关于 RAG 的论文，并简单介绍一下"))