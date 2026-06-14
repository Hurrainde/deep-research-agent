import json
import os
import atexit
os.environ.setdefault("HF_HUB_OFFLINE", "1")       # 模型已缓存，离线加载，不再联网核对
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import atexit

COLLECTION = "papers"
MODEL_NAME = "BAAI/bge-m3"

# 模型和 Qdrant 连接只初始化一次（加载模型较慢，避免每次查询都重载）
_model = SentenceTransformer(MODEL_NAME)
_client = QdrantClient(path="data/qdrant")
atexit.register(_client.close)   # ← 把 qclient 换成你那行实际的变量名


def search_papers(query: str, k: int = 5) -> str:
    """检索与 query 最相关的 k 篇论文，返回给模型阅读的文本（带编号、标题、摘要、链接）。"""
    qv = _model.encode(query, normalize_embeddings=True).tolist()
    hits = _client.query_points(COLLECTION, query=qv, limit=k).points

    if not hits:
        return "（没有检索到相关论文）"

    blocks = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        blocks.append(
            f"[{i}] {p['title']}\n"
            f"    摘要：{p['abstract'][:300]}...\n"
            f"    链接：{p['url']}"
        )
    return "\n\n".join(blocks)

def overview_themes() -> str:
    """返回所有研究主题群的摘要，用于回答'整体在研究哪些方向'这类全局问题。"""
    with open("data/communities.json", encoding="utf-8") as f:
        comms = json.load(f)
    blocks = []
    for c in comms:
        kw = "、".join(c["entities"][:8])
        blocks.append(f"【主题 {c['cid']}】关键词：{kw}\n{c['summary']}")
    return "\n\n".join(blocks)

def embed_texts(texts):
    """复用 BGE-M3 给文本编码（已归一化，点积即余弦）。"""
    return _model.encode(texts, normalize_embeddings=True)


if __name__ == "__main__":
    print(search_papers("graph-based retrieval for multi-hop questions", k=3))