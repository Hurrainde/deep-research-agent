# 深度研究智能体 (Deep Research Agent)

一个面向 ML 论文库的研究助手：结合**向量检索 (RAG)** 与**知识图谱检索 (GraphRAG)** 来回答问题。
一个 LLM agent 会**按问题类型路由**到合适的检索方式，并在回答中给出引用。

## 两种检索模式
- **具体问题**（"X 有哪些方法？"）→ 向量 RAG：在论文摘要上做语义检索。
- **全局/总览问题**（"整体在研究哪些方向？"）→ GraphRAG：基于全库知识图谱构建的社区摘要。

## 向量 RAG vs. GraphRAG —— 为什么需要 GraphRAG
同一个全局问题——*"这批论文整体在研究哪些方向？"*——用两条路分别回答：

- **A. 仅向量 RAG**（最相似的 8 篇）：得到一份零散清单，只是在描述"恰好检索到的那 8 篇论文"，
  其中还混入了"LLM + 进化计算""COVID-19 图机器学习"这类一次性话题——它们并非有代表性的主题。
  向量 RAG 把"我检索到了什么"误当成了"语料整体是什么"。
- **B. GraphRAG**（基于全图的社区摘要）：得到一份结构化、覆盖全库的研究格局——RAG 与知识整合、
  微调优化、多跳问答、知识图谱/GNN、生成式检索等。

> 回答全局问题时，向量 RAG 在结构上只能看到离查询最近的 k 篇（有偏的样本）；
> GraphRAG 读的是基于全图汇总的社区摘要，因此能真正覆盖语料。

<!-- 在这一行下面，粘贴你 demo_compare.py 的实际输出（裁剪一下即可）作为证据 -->
================================================================
【A. 仅向量 RAG】只看检索到的 8 篇相似论文
================================================================
根据提供的八篇论文资料，整体研究方向可以归纳为以下几个方面：

1. **检索增强生成（RAG）系统**（资料[1]）：综述RAG架构、信任框架及实际部署。
2. **大语言模型（LLM）的欺骗行为与AI安全**（资料[2]）：研究LLM的欺骗能力及其分类与影响。
……

以上八个方向覆盖了全部资料的研究主题，核心围绕大语言模型及其扩展应用，同时涉及RAG、多模态、进化算法和图机器学习等交叉领域。

================================================================
【B. GraphRAG】看全库主题群摘要
================================================================
根据提供的资料，这批论文整体研究以下几个主要方向，覆盖了检索增强、大语言模型优化、知识图谱应用、多跳推理、复杂任务决策等核心领域：

1. **检索增强生成（RAG）与动态知识整合**
   - 涉及主题0、3、4、5、6、7，核心研究如何通过检索外部知识（如文档、知识图谱）增强大语言模型的生成能力，解决幻觉、推理不足等问题，并探索动态检索时机（如多跳问答中的自适应检索）以及生成式检索（Generative Retrieval）的泛化能力。

2. **大语言模型的微调与指令遵循优化**
   - 涉及主题0、2，研究通过参数高效微调（如fine-tuning、instruction fine-tuning）和指令演化（如Evol-Instruct）提升模型对复杂指令的遵循能力，同时探索多智能体评估框架在零样本和少样本任务中的 表现。
……


## 流程 (Pipeline)
1. **建库** —— 从 arXiv 抓取论文元数据 (`scripts/build_corpus.py`)
2. **向量索引** —— BGE-M3 嵌入 → Qdrant (`scripts/build_index.py`)
3. **知识图谱** —— LLM 抽取实体/关系 (`extract_graph.py`)、实体消解 (`resolve_entities.py`)、
   写入 Neo4j (`build_graph.py`)
4. **社区** —— 在实体共现图上做 Louvain 社区发现 + LLM 主题摘要
   (`build_communities.py`、`build_community_summaries.py`)
5. **Agent** —— 在向量与图之间路由、带引用作答 (`src/agent.py`、`src/retrieval.py`)

## 技术栈
DeepSeek API · BGE-M3 · Qdrant · Neo4j Aura · networkx · Python

## 工程决策与说明
- **实体消解**：字符串归一化 + 嵌入聚类 + 一份小的人工别名表组合使用。
  纯嵌入消解会过度合并对比性概念（Small LM vs Large LM），也会漏掉裸缩写——已知局限，已记录。
- **社区发现基于共现图，而非抽取的关系图**：LLM 逐篇抽取的关系图过于稀疏（度数约 2），
  得不到有意义的主题；改在实体共现图上聚类，才得到连贯的社区。
- **免费额度约束**：Neo4j Aura Free 没有 GDS，所以社区发现放在客户端用 networkx 跑。

## 环境与配置
1. `conda create -n dra python=3.11 && conda activate dra`
2. `pip install -r requirements.txt`
3. 新建 `.env`，填入 `DEEPSEEK_API_KEY`、`NEO4J_URI`、`NEO4J_USER`、`NEO4J_PASSWORD`。

## 构建与运行（按顺序）
```bash
python scripts/build_corpus.py
python scripts/build_index.py
python scripts/extract_graph.py
python scripts/resolve_entities.py
python scripts/build_graph.py
python scripts/build_communities.py
python scripts/build_community_summaries.py
python src/agent.py            # 运行 agent
python src/demo_compare.py     # 向量 vs GraphRAG 对比
```

## 路线图
- [x] P0 —— 项目骨架 + LLM 连通
- [x] P1 —— 向量 RAG（带引用）
- [x] P2 —— GraphRAG（图 + 社区 + 路由）
- [ ] P3 —— orchestrator–subagent 编排架构
- [ ] P4 —— MCP 工具服务
- [ ] P5 —— 自管理记忆
- [ ] P6 —— 评估 (RAGAS) + 可观测性 + 打磨