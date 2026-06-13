import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server_params = StdioServerParameters(command="python", args=["src/mcp_server.py"])


async def main():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            resp = await session.list_tools()
            print("服务器暴露的工具：")
            for t in resp.tools:
                print(f"  - {t.name}: {t.description}")

            print("\n调用 search_papers ...")
            result = await session.call_tool("search_papers", {"query": "knowledge graph multi-hop QA"})
            print(result.content[0].text[:600])


if __name__ == "__main__":
    asyncio.run(main())