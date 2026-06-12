import os
import json
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
driver = GraphDatabase.driver(
    os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
)

with open("data/graph_resolved.json", encoding="utf-8") as f:
    docs = json.load(f)

# 把论文 / 去重实体 / 提及 / 关系摊平，方便批量写入
papers = [{"id": d["paper_id"], "title": d["title"]} for d in docs]
entities, mentions, relations = {}, [], []
for d in docs:
    for e in d["entities"]:
        entities[e["name"]] = e.get("type", "Concept")
        mentions.append({"paper_id": d["paper_id"], "name": e["name"]})
    for r in d["relations"]:
        relations.append({"source": r["source"], "target": r["target"],
                          "type": r["relation"], "paper_id": d["paper_id"]})
entity_list = [{"name": n, "type": t} for n, t in entities.items()]


def load(tx):
    # UNWIND 一次性灌一批，比逐条 MERGE 快得多
    tx.run("MATCH (n) DETACH DELETE n")   # 先清空，保证从干净的归一数据重建
    tx.run("UNWIND $rows AS row MERGE (p:Paper {id: row.id}) SET p.title = row.title", rows=papers)
    tx.run("UNWIND $rows AS row MERGE (e:Entity {name: row.name}) SET e.type = row.type", rows=entity_list)
    tx.run("""
        UNWIND $rows AS row
        MATCH (p:Paper {id: row.paper_id}), (e:Entity {name: row.name})
        MERGE (p)-[:MENTIONS]->(e)
    """, rows=mentions)
    tx.run("""
        UNWIND $rows AS row
        MERGE (a:Entity {name: row.source})
        MERGE (b:Entity {name: row.target})
        MERGE (a)-[:RELATED {type: row.type, paper_id: row.paper_id}]->(b)
    """, rows=relations)


with driver.session() as session:
    # 1) 约束要单独先建（schema 操作不能和数据写入混在一个事务里），也让 MERGE 走索引更快
    session.run("CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE")
    session.run("CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
    # 2) 批量写入
    session.execute_write(load)
    # 3) 验证 + 看看图里最“中心”的实体
    n_paper = session.run("MATCH (p:Paper) RETURN count(p) AS c").single()["c"]
    n_ent = session.run("MATCH (e:Entity) RETURN count(e) AS c").single()["c"]
    n_rel = session.run("MATCH ()-[r:RELATED]->() RETURN count(r) AS c").single()["c"]
    top = session.run("""
        MATCH (e:Entity)<-[:MENTIONS]-(:Paper)
        RETURN e.name AS name, count(*) AS papers
        ORDER BY papers DESC LIMIT 5
    """).data()

driver.close()

print(f"已写入 Neo4j：{n_paper} 篇论文、{n_ent} 个去重实体、{n_rel} 条实体关系\n")
print("被最多论文提及的实体（图里的“枢纽”）：")
for row in top:
    print(f"  {row['papers']:>3} 篇 — {row['name']}")