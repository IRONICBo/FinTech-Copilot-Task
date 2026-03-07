"""
Yahoo Finance MCP Client — connects to mcp_server.py via stdio transport.

Uses the `mcp` Python SDK (ClientSession + stdio_client) to call tools exposed
by the MCP server. Each public method bridges async MCP calls to synchronous
interfaces expected by the Flask API.
"""

import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MCP_SERVER_PATH = os.path.join(os.path.dirname(__file__), "mcp_server.py")


class YahooFinanceTools:
    """MCP client wrapping 5 Yahoo Finance tools."""

    def __init__(self):
        self._server_params = StdioServerParameters(
            command=sys.executable,
            args=[MCP_SERVER_PATH],
        )

    def _call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Synchronous bridge to async MCP tool call."""
        return asyncio.run(self._async_call_tool(tool_name, arguments))

    async def _async_call_tool(self, tool_name: str, arguments: dict) -> dict:
        """Call an MCP tool via stdio transport."""
        async with stdio_client(self._server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                for content in result.content:
                    if content.type == "text":
                        return json.loads(content.text)
                return {"error": "No text content in MCP response"}

    # -- Public methods matching server tool names --

    def get_price_history(self, ticker: str, period: str = "1y") -> dict:
        """Get stock price and period performance via MCP."""
        return self._call_tool("get_stock_price", {"ticker": ticker, "period": period})

    def get_fundamentals(self, ticker: str) -> dict:
        """Get fundamental metrics via MCP."""
        return self._call_tool("get_fundamentals", {"ticker": ticker})

    def get_news(self, ticker: str) -> dict:
        """Get recent news via MCP."""
        return self._call_tool("get_news", {"ticker": ticker})

    def get_analyst_recommendations(self, ticker: str) -> dict:
        """Get analyst ratings via MCP."""
        return self._call_tool("get_analyst_ratings", {"ticker": ticker})

    def get_income_statement(self, ticker: str) -> dict:
        """Get income statement via MCP."""
        return self._call_tool("get_income_statement", {"ticker": ticker})
