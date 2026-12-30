"""
src/modelhub/mcp_client.py
--------------------------
Thin MCP stdio client connecting the AI Agent to the Rank 1 read-only
Stock Market MCP Server (python -m mcp_server.server).
"""

import asyncio
import json
import logging
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger("modelhub.mcp_client")


def _server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
    )


async def _list_tools_async() -> list[dict[str, Any]]:
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            return [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "inputSchema": tool.inputSchema or {"type": "object", "properties": {}},
                }
                for tool in result.tools
            ]


async def _call_tool_async(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments or {})
            if getattr(result, "isError", False):
                return {"ok": False, "error": f"Tool '{name}' returned an error."}
            for block in result.content:
                text = getattr(block, "text", None)
                if text is not None:
                    try:
                        parsed = json.loads(text)
                        return parsed if isinstance(parsed, dict) else {"ok": True, "data": parsed}
                    except json.JSONDecodeError:
                        return {"ok": True, "text": text}
            return {"ok": True, "data": []}


def discover_mcp_tools() -> list[dict[str, Any]]:
    """Synchronously discover all tools exposed by the ModelHub MCP server."""
    return asyncio.run(_list_tools_async())


def invoke_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Synchronously invoke a single read-only tool on the ModelHub MCP server."""
    return asyncio.run(_call_tool_async(name, arguments))
