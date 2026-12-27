import asyncio
import httpx
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

load_dotenv()

async def main():
    token = input("Enter login token: ").strip()

    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {token}"},
        timeout=30
    ) as client:
        async with streamable_http_client(
            "http://127.0.0.1:8001/mcp",
            http_client=client
        ) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.list_tools()
                print("REGISTERED MCP TOOLS:")
                for tool in result.tools:
                    print("-", tool.name)

asyncio.run(main())
