import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import re
import json
from collections import Counter
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

with open("data/graph.json", encoding="utf-8") as f:
    docs = json.load(f)

freq = Counter()
for d in docs:
    for e in d["entities"]:
        freq[e["name"]] += 1
names = list(freq.keys())
print(f"原始去重实体：{len(names)} 个")


def normalize(name):
    n = name.lower()
    n = re.sub(r"\(.*?\)", "", n)     # 去掉括号及内部缩写，如 "(LLMs)"
    n = re.sub(r"[-_/]", " ", n)      # 连字符等统一为空格
    n = re.sub(r"\s+", " ", n).strip()
    return n or name.lower()


# 第一层：按规范化字符串确定性合并（大小写/复数/括号变体，零风险）
norm_to_names = {}
for name in names:
    norm_to_names.setdefault(normalize(name), []).append(name)
norm_keys = list(norm_to_names.keys())
print(f"规范化后剩 {len(norm_keys)} 个 key，再用 embedding 抓语义变体...")

# 第二层：对规范化 key 做嵌入聚类，阈值收紧到 0.08，减少误合
model = SentenceTransformer("BAAI/bge-m3")
vecs = model.encode(norm_keys, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
labels = AgglomerativeClustering(
    n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.08,
).fit_predict(np.asarray(vecs))

clusters = {}
for norm_key, label in zip(norm_keys, labels):
    clusters.setdefault(label, []).extend(norm_to_names[norm_key])

canon_map = {}
for members in clusters.values():
    canonical = max(members, key=lambda n: (freq[n], len(n)))
    for m in members:
        canon_map[m] = canonical

# 人工别名：embedding 合不动的纯缩写，最后兜底（看到别的就往里加）
ALIASES = {
    "RAG": "Retrieval-Augmented Generation",
    "LLMs": "Large Language Models",
    "LLM": "Large Language Models",
}
for variant, target in ALIASES.items():
    if variant in canon_map:
        canon_map[variant] = canon_map.get(target, target)
        print(f"  别名兜底：{variant} → {canon_map[variant]}")

merged = sorted([m for m in clusters.values() if len(m) > 1], key=len, reverse=True)
print(f"\n合并了 {len(merged)} 组，最大的几组：")
for members in merged[:15]:
    canonical = canon_map[members[0]]
    others = "、".join(n for n in members if n != canonical)
    print(f"  {canonical}  ←  {others}")

for d in docs:
    for e in d["entities"]:
        e["name"] = canon_map.get(e["name"], e["name"])
    for r in d["relations"]:
        r["source"] = canon_map.get(r["source"], r["source"])
        r["target"] = canon_map.get(r["target"], r["target"])

with open("data/graph_resolved.json", "w", encoding="utf-8") as f:
    json.dump(docs, f, ensure_ascii=False, indent=2)

print(f"\n归一后：{len(names)} → {len(set(canon_map.values()))} 个实体，已存到 data/graph_resolved.json")