import json
from concurrent.futures import ThreadPoolExecutor
from agent import client
from subagent import research

DECOMPOSE_SYSTEM = (
    "你是研究主控。把用户的复杂问题拆成 2-4 个互补、可独立调查的子问题，"
    "覆盖不同侧面、彼此不重叠。"
    "只输出 JSON：{\"subquestions\": [\"...\", \"...\"]}，不要任何其它文字。"
)

SYNTHESIZE_SYSTEM = (
    "你是研究主控。下面是各子智能体的调查结论，每条已带固定来源编号 [n]。"
    "请综合成连贯、结构化的回答，直接回应用户原始问题，正文用这些 [n] 标注来源。"
    "【严禁】自己写参考文献列表、写出论文标题或链接、新增或改动编号——"
    "参考文献由系统统一附在末尾。你只写分析正文。"
)


def decompose(question: str) -> list[str]:
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "system", "content": DECOMPOSE_SYSTEM},
                  {"role": "user", "content": question}],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)["subquestions"]


def synthesize(question: str, findings_text: str) -> str:
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "system", "content": SYNTHESIZE_SYSTEM},
                  {"role": "user", "content": f"用户原始问题：{question}\n\n各子智能体的调查结论：\n{findings_text}"}],
    )
    return resp.choices[0].message.content


def orchestrate(question: str) -> str:
    subqs = decompose(question)
    print(f"[主控拆出 {len(subqs)} 个子问题]")
    for i, q in enumerate(subqs, 1):
        print(f"  {i}. {q}")

    with ThreadPoolExecutor(max_workers=len(subqs)) as ex:
        results = list(ex.map(research, subqs))   # 每个是 [{point,title,url}]

    # 代码统一收集来源、去重、编号（不交给 LLM，杜绝编造）
    sources = {}                                  # url -> [编号, 标题]
    for findings in results:
        for f in findings:
            if f["url"] not in sources:
                sources[f["url"]] = [len(sources) + 1, f["title"]]

    # 每条发现配上固定编号，喂给综合器
    blocks = []
    for subq, findings in zip(subqs, results):
        lines = [f"- {f['point']} [{sources[f['url']][0]}]" for f in findings]
        blocks.append(f"【子问题】{subq}\n" + "\n".join(lines))
    findings_text = "\n\n".join(blocks)

    print("\n[汇总中...]\n")
    body = synthesize(question, findings_text)

    # 参考列表由代码拼，100% 对得上
    bib = "\n".join(f"{idx}. {title} — {url}"
                    for url, (idx, title) in sorted(sources.items(), key=lambda kv: kv[1][0]))
    return f"{body}\n\n【参考文献】\n{bib}"


if __name__ == "__main__":
    q = "对比缓解 RAG 幻觉的几类主流方法，并说明知识图谱在其中起什么作用。"
    print(orchestrate(q))