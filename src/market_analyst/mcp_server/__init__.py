"""Optional MCP server that offers the stock and news tools to other programs.

The worker does not need it: a research run calls the same tools in its own process.
"""

from market_analyst.mcp_server.server import build_server, run

__all__ = ["build_server", "run"]
