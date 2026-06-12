import os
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


if __name__ == "__main__":
    print(search_papers("graph-based retrieval for multi-hop questions", k=3))