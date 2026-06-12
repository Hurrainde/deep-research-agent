import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from retrieval import search_papers, overview_themes

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

tools = [
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": "向量检索：针对【具体问题】按语义找最相关的几篇论文（返回标题/摘要/链接）。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "检索关键词（英文更好）"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "overview_themes",
            "description": "GraphRAG 全局视图：返回整个论文库的研究主题群摘要。用于【全局/总览类问题】，如'这批论文整体在研究哪些方向'。无参数。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
available = {"search_papers": search_papers, "overview_themes": overview_themes}

SYSTEM = (
    "你是论文研究助手，有两种检索工具：\n"
    "- search_papers：针对具体问题找最相关的几篇论文（向量检索）。\n"
    "- overview_themes：回答关于整个论文库'有哪些研究方向/主题/全局格局'的问题（GraphRAG 全局视图）。\n"
    "先判断问题是【具体】还是【全局】，选对工具再作答。"
    "引用论文时用 [编号] 标注、末尾列出标题和链接；检索不到就如实说，不要编造。"
)


def run(question: str) -> str:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    while True:
        resp = client.chat.completions.create(model="deepseek-v4-flash", messages=messages, tools=tools)
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        for call in msg.tool_calls:
            fn = available[call.function.name]
            args = json.loads(call.function.arguments)
            print(f"[agent 调用了：{call.function.name}({args})]")   # 让你看见它选了哪个工具
            result = fn(**args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})


if __name__ == "__main__":
    print(run("有哪些用知识图谱做多跳问答的方法？"))