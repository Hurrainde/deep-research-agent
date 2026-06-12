import os
from itertools import combinations
from collections import Counter
from dotenv import load_dotenv
from neo4j import GraphDatabase
import networkx as nx

load_dotenv()
driver = GraphDatabase.driver(
    os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
)

# 1) 拉每篇论文提到的实体
with driver.session() as session:
    rows = session.run("""
        MATCH (p:Paper)-[:MENTIONS]->(e:Entity)
        RETURN p.id AS paper, collect(e.name) AS ents
    """).data()

# 2) 只保留“被 ≥2 篇论文提到”的核心实体（砍掉一次性长尾噪声）
paper_count = Counter()
for r in rows:
    for e in set(r["ents"]):
        paper_count[e] += 1
core = {e for e, c in paper_count.items() if c >= 2}
print(f"被 ≥2 篇论文提到的核心实体：{len(core)} 个")

# 3) 建“共现图”：同篇一起出现的实体连边，权重 = 共现篇数
co = Counter()
for r in rows:
    ents = sorted(e for e in set(r["ents"]) if e in core)
    for a, b in combinations(ents, 2):
        co[(a, b)] += 1
G = nx.Graph()
for (a, b), w in co.items():
    G.add_edge(a, b, weight=w)
print(f"共现图：{G.number_of_nodes()} 个实体、{G.number_of_edges()} 条边")

# 4) 加权 Louvain 社区检测
communities = sorted(
    nx.community.louvain_communities(G, weight="weight", seed=42, resolution=1.0),
    key=len, reverse=True,
)
print(f"\n检测到 {len(communities)} 个社区，最大的几个（用最高频实体当代表）：")
for i, comm in enumerate(communities[:8]):
    rep = sorted(comm, key=lambda e: paper_count[e], reverse=True)[:6]
    print(f"  社区 {i}（{len(comm)} 个实体）：{'、'.join(rep)}")

# 5) 社区编号写回 Neo4j
node_comm = [{"name": n, "cid": i} for i, comm in enumerate(communities) for n in comm]
with driver.session() as session:
    session.run("MATCH (e:Entity) REMOVE e.community")   # 先清掉上次留下的旧社区编号
    session.run("""
        UNWIND $rows AS row
        MATCH (e:Entity {name: row.name})
        SET e.community = row.cid
    """, rows=node_comm)

driver.close()
print("\n已把社区编号写回 Neo4j")