import os
import json
import arxiv

# 你关心的主题，随时可以改成自己的方向
QUERIES = [
    "retrieval augmented generation",
    "large language model agents",
    "knowledge graph retrieval",
]
PER_QUERY = 60  # 每个主题抓多少篇

os.makedirs("data", exist_ok=True)

client = arxiv.Client()
papers = {}  # 用 dict + id 去重（不同主题可能抓到同一篇）

for q in QUERIES:
    print(f"正在抓取：{q} ...")
    search = arxiv.Search(
        query=q,
        max_results=PER_QUERY,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    for r in client.results(search):
        papers[r.entry_id] = {
            "id": r.entry_id,
            "title": r.title.strip(),
            "abstract": r.summary.strip().replace("\n", " "),
            "authors": [a.name for a in r.authors],
            "url": r.pdf_url,
            "published": r.published.strftime("%Y-%m-%d"),
        }

papers = list(papers.values())
with open("data/papers.json", "w", encoding="utf-8") as f:
    json.dump(papers, f, ensure_ascii=False, indent=2)

print(f"\n完成：共 {len(papers)} 篇论文，已存到 data/papers.json")