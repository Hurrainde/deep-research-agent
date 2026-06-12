import json
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

COLLECTION = "papers"
MODEL_NAME = "BAAI/bge-m3"

# 1) 读语料
with open("data/papers.json", encoding="utf-8") as f:
    papers = json.load(f)
print(f"读到 {len(papers)} 篇论文")

# 2) 加载 embedding 模型（首次会下载，走 hf-mirror；有 GPU 用 GPU，没有就 CPU，都行）
model = SentenceTransformer(MODEL_NAME)

# 3) 把"标题 + 摘要"批量编码成向量（一次性批处理，比逐条快得多）
texts = [f"{p['title']}. {p['abstract']}" for p in papers]
vectors = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,   # bge 系列要归一化，配 cosine 距离
)

# 4) 连本地 Qdrant（文件模式，不用 Docker），建集合
client = QdrantClient(path="data/qdrant")
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
client.create_collection(
    COLLECTION,
    vectors_config=models.VectorParams(
        size=vectors.shape[1],          # bge-m3 是 1024 维
        distance=models.Distance.COSINE,
    ),
)

# 5) 把向量 + 论文信息一起存进去
points = [
    models.PointStruct(id=i, vector=vec.tolist(), payload=papers[i])
    for i, vec in enumerate(vectors)
]
client.upsert(COLLECTION, points=points)
print(f"已索引 {client.count(COLLECTION).count} 篇到 Qdrant（存在 data/qdrant）")

# 6) 冒烟测试：随手查一句，看回来的是不是相关论文
q = "what is retrieval augmented generation"
qv = model.encode(q, normalize_embeddings=True).tolist()
hits = client.query_points(COLLECTION, query=qv, limit=3).points
print(f"\n测试查询：{q}")
for h in hits:
    print(f"  [{h.score:.3f}] {h.payload['title']}")