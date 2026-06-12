import os
from dotenv import load_dotenv
from openai import OpenAI
from retrieval import search_papers, overview_themes

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

QUESTION = "这批论文整体在研究哪些研究方向？请尽量覆盖全貌。"

def answer(context, label):
    prompt = f"只能基于下面的资料回答问题，不要用资料外的知识。\n资料：\n{context}\n\n问题：{QUESTION}"
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    print(f"\n{'='*64}\n{label}\n{'='*64}")
    print(resp.choices[0].message.content)

# A) 只用向量 RAG：拿“最相似的 8 篇论文”当全部资料
answer(search_papers(QUESTION, k=8), "【A. 仅向量 RAG】只看检索到的 8 篇相似论文")

# B) 用 GraphRAG：拿全库 8 个主题群摘要当资料
answer(overview_themes(), "【B. GraphRAG】看全库主题群摘要")