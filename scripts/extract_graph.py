import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

PROMPT = """你是知识抽取器。从给定论文的标题和摘要中，抽取关键实体和它们之间的关系。
实体类型限定为：Method（方法/模型）、Task（任务/问题）、Concept（概念/技术）。
只输出 JSON，格式如下：
{
  "entities": [{"name": "...", "type": "Method|Task|Concept"}],
  "relations": [{"source": "实体名", "relation": "关系（动词短语）", "target": "实体名"}]
}
实体名用论文里的标准说法，简洁规范。"""


def extract_one(paper):
    text = f"标题：{paper['title']}\n摘要：{paper['abstract']}"
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": text},
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )
    data = json.loads(resp.choices[0].message.content)
    return {
        "paper_id": paper["id"],
        "title": paper["title"],
        "entities": data.get("entities", []),
        "relations": data.get("relations", []),
    }


def main():
    with open("data/papers.json", encoding="utf-8") as f:
        papers = json.load(f)

    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:   # 并发 8 路，比逐条快十几倍
        futures = {ex.submit(extract_one, p): p for p in papers}
        for fut in tqdm(as_completed(futures), total=len(papers), desc="抽取实体关系"):
            try:
                results.append(fut.result())
            except Exception as e:
                p = futures[fut]
                print(f"\n跳过《{p['title'][:40]}...》：{e}")

    with open("data/graph.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    n_ent = sum(len(r["entities"]) for r in results)
    n_rel = sum(len(r["relations"]) for r in results)
    print(f"\n完成：{len(results)} 篇，共抽取 {n_ent} 个实体、{n_rel} 条关系，存到 data/graph.json")


if __name__ == "__main__":
    main()