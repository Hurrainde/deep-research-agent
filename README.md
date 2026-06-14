# 深度研究智能体 (Deep Research Agent)

面向 ML 论文库的研究助手：结合**向量检索 (RAG)** 与**知识图谱检索 (GraphRAG)**，用**多智能体编排**处理复杂问题、用**自管理记忆**保持跨会话连续性，输出**带引用的答案**。整个系统还**暴露为标准 MCP server**，可被任意 MCP host 调用。

## 核心能力
- **双检索 + 路由**：具体问题走向量检索；全局/总览问题走 GraphRAG 社区摘要。
- **复杂度分流**：简单问题用单 agent；复杂问题用 orchestrator–subagent 多智能体。
- **Corrective-RAG**：子智能体检索后自评质量，不足则改写查询重试。
- **确定性引用**：文献数据由代码统一收集编号，杜绝 LLM 编造标题。
- **自管理三层记忆**：工作 / 情景 / 语义，智能体自主决定记什么、何时蒸馏。
- **MCP server**：暴露 `search_papers / overview_themes / deep_research` 三个标准工具。
- **评估 + 可观测**：LLM-as-judge 评估 + 每次查询的结构化 trace。

## 系统架构（一次查询的流转）
- 召回相关记忆（语义检索）注入上下文
- 路由判断 simple / complex
  - simple → 单 agent（向量检索 or GraphRAG 全局视图，按问题选）
  - complex → orchestrator：拆子问题 → 并行子智能体（隔离上下文 + CRAG）→ 顶层确定性汇总 + 统一编号引用
- 自管理写入记忆（判断是否值得记 / 攒多了蒸馏为语义层）

## 向量 RAG vs. GraphRAG
全局问题下，向量 RAG 只能看到离查询最近的 k 篇（有偏样本），GraphRAG 读全图社区摘要、能覆盖全貌。
<!-- 在此粘贴 demo_compare.py 的对比输出 -->
================================================================
【A. 仅向量 RAG】只看检索到的 8 篇相似论文
================================================================
这批论文整体围绕**大型语言模型（LLM）** 展开，涵盖以下几个主要研究方向：

1. **检索增强生成（RAG）**：如[1]对RAG架构与信任框架的系统综述。
2. **LLM的欺骗行为与安全性**：如[2]探讨LLM的欺骗能力。
3. **指令微调与特定领域应用**：如[3]研究指令微调LLM在临床和生物医学任务中的零样本/少样本学习。
4. **因果推理评估**：如[4]对LLM因果推理基准的批判性综述。
5. **LLM的固有局限与改进**：如[5]讨论时间知识截止、数学错误、错误信息生成等问题，并提出检索增强等解决方案。
6. **多模态大语言模型（MLLM）**：如[6]对多模态LLM（如GPT-4V）的综述。
7. **LLM与进化计算的结合**：如[7]综述LLM与进化算法的交互。
8. **图机器学习与知识图谱补全**：如[8]利用知识补全改进图嵌入，并以COVID-19传播为案例验证。

综上，这些论文覆盖了LLM的架构增强、安全伦理、领域适应、能力评估、固有缺陷、多模态扩展、跨学科融合以及图学习应用等多个方面。

================================================================
【B. GraphRAG】看全库主题群摘要
================================================================
这批论文整体研究以下主要方向，覆盖了检索增强、模型优化、知识融合与复杂推理等多个层面：

1. **检索增强生成（RAG）**：包括动态检索、多跳推理中的自适应检索、基于图结构的检索（如GraphRAG），以及生成式检索（Generative Retrieval）与泛化能力优化。
2. **大语言模型（LLM）的优化与微调**：涉及指令微调（如Evol-Instruct）、参数高效微调、多智能体评估框架、强化学习，以及通过思维链（Chain of Thoughts）提升推理能力。
3. **知识图谱与图神经网络结合的信息检索**：利用知识图谱、图嵌入和GNN提升会话搜索、文档检索、问答系统的性能，并关注模型可解释性。
4. **复杂任务中的多步规划与自主决策**：结合树搜索、图记忆、离线强化学习等技术，在网页购物、游戏、医疗问答等场景中实现目标导向的知识获取与推理。
5. **神经架构搜索与检索增强的模型改进**：通过检索外部知识优化模型设计（如神经架构搜索），并应用于音频深度伪造检测等特定任务。
6. **多跳问答（Multi-hop QA）与推理链**：聚焦HotpotQA、2WikiMultiHopQA等基准，研究动态迭代检索、多任务生成、相关性采样等方法，提升逐步推理的准确性与效率。
7. **生成式检索与泛化**：探索约束解码、相关性优化、少样本索引等技术，增强生成式检索的效果及其在不同任务间的可推广性。

这些方向相互交叉，共同服务于提升语言模型的知识利用、推理能力、任务适应性和生成可靠性。

## 多智能体的代价（工程判断）
同一复杂问题实测：单 agent ≈ 3 次调用 / 6.3K tokens；多智能体 ≈ 24 次 / 67.7K tokens —— **约 10.7× token 溢价**。故按复杂度分流，仅在必要时启用多智能体。

## 评估与发现
LLM-as-judge 评估基线 RAG（忠实度 / 答案相关性 / 上下文相关性）。核心发现：**上下文相关性是瓶颈**——检索命中时忠实度/相关性很高，语料覆盖不足时通过“诚实拒答”或“参数知识兜底”两种模式劣化。基线 vs CRAG 的 A/B 显示聚合指标变化落在评估噪声内，进一步坐实**瓶颈在语料覆盖而非查询质量**。
<!-- 在此粘贴 eval / eval_compare 的分数 -->
- 有哪些缓解 RAG 幻觉的方法？…  忠实=1.00  相关=1.00  上下文=0.80
- 知识图谱如何增强检索？…  忠实=1.00  相关=1.00  上下文=0.90
- 什么是生成式检索？…  忠实=1.00  相关=1.00  上下文=0.70
- 多跳问答常用哪些技术？…  忠实=1.00  相关=1.00  上下文=0.30
- RAG 和微调在引入外部知识上有何不…  忠实=0.00  相关=1.00  上下文=0.10
- Agentic RAG 的核心思想是…  忠实=1.00  相关=0.00  上下文=0.00

==================================================
忠实度 faithfulness        : 0.833
答案相关性 answer relevancy : 0.833
上下文相关性 context relevance: 0.467

=== 基线：朴素 search_papers (k=5) ===

=== CRAG：检索 → 评估 → 改写重试 ===
  [CRAG 第 1 轮] 查询='有哪些缓解 RAG 幻觉的方法？' → 不足，改写重试
  [CRAG 第 2 轮] 查询='methods to mitigate hallucinations in retrieval augmented generation' → 足够
  [CRAG 第 1 轮] 查询='知识图谱如何增强检索？' → 足够
  [CRAG 第 1 轮] 查询='什么是生成式检索？' → 足够
  [CRAG 第 1 轮] 查询='多跳问答常用哪些技术？' → 不足，改写重试
  [CRAG 第 2 轮] 查询='common techniques for multi-hop question answering' → 不足，改写重试
  [CRAG 第 1 轮] 查询='RAG 和微调在引入外部知识上有何不同？' → 不足，改写重试
  [CRAG 第 2 轮] 查询='RAG vs fine-tuning for incorporating external knowledge differences' → 不足，改写重试
  [CRAG 第 1 轮] 查询='Agentic RAG 的核心思想是什么？' → 不足，改写重试
  [CRAG 第 2 轮] 查询='core idea of agentic RAG' → 不足，改写重试

========================================
指标            基线  →  CRAG
忠实度          1.000  →  0.825
答案相关性      0.833  →  1.000
上下文相关性    0.575  →  0.525

## 技术栈
DeepSeek API · BGE-M3 · Qdrant · Neo4j Aura · networkx · MCP (FastMCP) · Python

## 工程决策与发现
- **实体消解**：归一化 + 嵌入聚类 + 别名表；纯嵌入会过度合并对比性概念、漏裸缩写（已记录局限）。
- **社区基于共现图**：逐篇抽取的关系图太稀疏，改在实体共现图上做 Louvain 才得到连贯主题。
- **引用与生成分离**：发现多智能体综合层会编造论文标题，于是把文献数据交给代码确定性处理、LLM 只写正文。
- **LLM JSON 容错**：结构化输出做防御性解析 + 重试 + 单点失败降级。
- **多智能体代价**：实测 10.7× token 溢价 → 按复杂度分流。
- **评估诚实性**：小规模 LLM-judge 有噪声，读“每题行为”比聚合分更可靠；A/B 未盲目宣称 CRAG 胜出，而是据此定位真正瓶颈。
- **免费额度约束**：Neo4j Aura Free 无 GDS，社区发现放客户端 networkx。

## 环境与运行
```bash
conda create -n dra python=3.11 && conda activate dra
pip install -r requirements.txt
# 新建 .env：DEEPSEEK_API_KEY / NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD

# 构建（按顺序）
python scripts/build_corpus.py
python scripts/build_index.py
python scripts/extract_graph.py
python scripts/resolve_entities.py
python scripts/build_graph.py
python scripts/build_communities.py
python scripts/build_community_summaries.py

# 使用
python src/main.py "你的问题"          # 完整系统（路由 + 记忆 + 编排）
python src/mcp_client_demo.py           # 验证 MCP server
python src/eval.py                      # 评估
python src/eval_compare.py              # 基线 vs CRAG A/B
```

## 路线图
- [x] P0 骨架 + LLM 连通
- [x] P1 向量 RAG（带引用）
- [x] P2 GraphRAG（图 + 社区 + 路由）
- [x] P3 orchestrator–subagent + 分流 + Corrective-RAG
- [x] P4 MCP server（FastMCP）
- [x] P5 自管理三层记忆
- [x] P6 评估 + 可观测 + 打磨
- 后续可深入：实时/扩充语料、更细粒度 trace span、项目正式打包