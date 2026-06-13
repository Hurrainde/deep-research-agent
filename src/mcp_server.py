import os
import sys
import contextlib

# 先切到项目根目录，让 retrieval 里 data/ 的相对路径找得到
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP
from retrieval import search_papers as _search, overview_themes as _overview
from main import answer as _answer

mcp = FastMCP("deep-research-agent")


@mcp.tool()
def search_papers(query: str) -> str:
    """向量检索：针对具体问题，按语义找最相关的几篇 ML 论文（标题/摘要/链接）。"""
    return _search(query, k=5)


@mcp.tool()
def overview_themes() -> str:
    """GraphRAG 全局视图：返回整个论文库的研究主题群摘要，用于'整体有哪些研究方向'这类全局问题。"""
    return _overview()


@mcp.tool()
def deep_research(question: str) -> str:
    """深度研究：自动判断复杂度，简单走单 agent，复杂走多智能体编排（拆解 + 并行子智能体 + CRAG + 带引用汇总）。"""
    # 管线内部有不少进度 print()；stdio 模式下 stdout 是 MCP 协议通道，必须把这些打印改走 stderr
    with contextlib.redirect_stdout(sys.stderr):
        return _answer(question)


if __name__ == "__main__":
    mcp.run()   # 默认 stdio 传输，供 MCP host（如 Claude Desktop）以子进程方式启动