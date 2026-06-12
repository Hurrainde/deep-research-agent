import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from neo4j import GraphDatabase
from openai import OpenAI
from tqdm import tqdm

load_dotenv()
driver = GraphDatabase.driver(
    os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
)
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

# 从 Neo4j 取每个社区的实体，以及“提及该社区实体最多”的几篇代表论文
with driver.session() as session:
    ent_rows = session.run("""
        MATCH (e:Entity) WHERE e.community IS NOT NULL
        RETURN e.community AS cid, collect(e.name) AS entities
    """).data()
    paper_rows = session.run("""
        MATCH (p:Paper)-[:MENTIONS]->(e:Entity)
        WHERE e.community IS NOT NULL
        WITH e.community AS cid, p, count(e) AS hits
        ORDER BY hits DESC
        WITH cid, collect(p.title)[..5] AS titles
        RETURN cid, titles
    """).data()
driver.close()

papers_by_comm = {r["cid"]: r["titles"] for r in paper_rows}
communities = [
    {"cid": r["cid"], "entities": r["entities"], "papers": papers_by_comm.get(r["cid"], [])}
    for r in ent_rows if len(r["entities"]) >= 3      # 只给像样的社区写摘要
]
print(f"给 {len(communities)} 个社区生成摘要...")

PROMPT = """下面是一个研究主题群里的关键实体，以及涉及它们的几篇论文标题。
用 2-3 句中文概括这个主题群整体在研究什么方向。只输出摘要本身，不要任何前缀。"""

def summarize(c):
    ctx = f"实体：{', '.join(c['entities'])}\n代表论文：\n" + "\n".join(f"- {t}" for t in c["papers"])
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": ctx}],
        temperature=0.3,
    )
    return {"cid": c["cid"], "entities": c["entities"], "summary": resp.choices[0].message.content.strip()}

results = []
with ThreadPoolExecutor(max_workers=8) as ex:
    futures = [ex.submit(summarize, c) for c in communities]
    for fut in tqdm(as_completed(futures), total=len(communities)):
        results.append(fut.result())

results.sort(key=lambda x: x["cid"])
with open("data/communities.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n完成，{len(results)} 段社区摘要存到 data/communities.json\n")
for r in results:
    print(f"【社区 {r['cid']}】{r['summary']}\n")