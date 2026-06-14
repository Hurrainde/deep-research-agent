import os
import json
import re
import time
import numpy as np
from retrieval import embed_texts
from agent import client

MEM_FILE = "data/memory.json"
CONSOLIDATE_AT = 3      # 情景攒到这个数就蒸馏成语义笔记（演示设小，实际可调大）


def _load():
    if os.path.exists(MEM_FILE):
        with open(MEM_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"episodes": [], "notes": []}


def _save(mem):
    with open(MEM_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)


def _extract_json(content):
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def remember(question, summary):
    mem = _load()
    mem["episodes"].append({"question": question, "summary": summary, "ts": time.time()})
    _save(mem)


def curate(question, answer):
    """自管理写入：让智能体自己判断这轮值不值得记。"""
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {"role": "system", "content":
                "判断这轮研究问答是否值得存入长期记忆（有实质、可复用的结论才值得；闲聊/无结论/重复则不值得）。"
                "只输出 JSON：{\"worth\": true 或 false, \"summary\": \"若值得，一句不超过40字的核心结论；否则留空\"}。"},
            {"role": "user", "content": f"问题：{question}\n\n回答：{answer}"},
        ],
        response_format={"type": "json_object"},
    )
    try:
        data = _extract_json(resp.choices[0].message.content)
    except Exception:
        return
    if not data.get("worth"):
        print("[记忆：本轮判定不值得记，跳过]")
        return
    remember(question, data.get("summary", ""))
    print("[记忆：已写入情景记忆]")
    consolidate()


def consolidate():
    """情景攒多了 → 蒸馏成语义笔记并清空情景（episodic → semantic）。"""
    mem = _load()
    if len(mem["episodes"]) < CONSOLIDATE_AT:
        return
    joined = "\n".join(f"- 问：{e['question']} 结论：{e['summary']}" for e in mem["episodes"])
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[
            {"role": "system", "content":
                "把下面多条研究记录蒸馏成 2-4 条更抽象、可长期复用的要点笔记。"
                "只输出 JSON：{\"notes\": [\"...\"]}。"},
            {"role": "user", "content": joined},
        ],
        response_format={"type": "json_object"},
    )
    try:
        notes = _extract_json(resp.choices[0].message.content).get("notes", [])
    except Exception:
        return
    mem["notes"].extend(notes)
    mem["episodes"] = []          # 已蒸馏，压缩掉原始情景
    _save(mem)
    print(f"[记忆：consolidate → 蒸馏出 {len(notes)} 条语义笔记，已压缩情景]")


def recall(query, k=3):
    """从语义笔记 + 情景记忆里语义召回。"""
    mem = _load()
    items = [("笔记", n) for n in mem["notes"]] + \
            [("情景", e["question"] + "。" + e["summary"]) for e in mem["episodes"]]
    if not items:
        return ""
    texts = [t for _, t in items]
    qv = embed_texts([query])[0]
    mv = np.array(embed_texts(texts))
    sims = mv @ qv
    top = np.argsort(-sims)[:k]
    return "\n".join(f"[{items[i][0]}] {items[i][1]}" for i in top)