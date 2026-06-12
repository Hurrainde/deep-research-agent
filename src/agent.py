import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from retrieval import search_papers   # 同在 src/ 下，直接导入真实检索

load_dotenv()
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

tools = [{
    "type": "function",
    "function": {
        "name": "search_papers",
        "description": "在论文库里检索相关论文，返回带编号、标题、摘要、链接的结果",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词（用英文效果更好，论文是英文的）"},
            },
            "required": ["query"],
        },
    },
}]
available = {"search_papers": search_papers}

SYSTEM = (
    "你是论文研究助手。回答前先用 search_papers 检索相关论文，再基于检索到的内容作答。"
    "引用具体说法时用 [编号] 标注来源，并在末尾列出引用论文的标题和链接。"
    "检索不到相关内容就如实说明，绝不编造论文。"
)


def run(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    while True:
        resp = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=messages,
            tools=tools,
        )
        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            return msg.content

        for call in msg.tool_calls:
            fn = available[call.function.name]
            args = json.loads(call.function.arguments)
            result = fn(**args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })


if __name__ == "__main__":
    print(run("GraphRAG 这类图检索方法，解决了普通向量 RAG 的什么问题？"))