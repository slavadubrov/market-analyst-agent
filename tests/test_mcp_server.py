"""Tests for the MCP sidecar (Part 5: secret-broker / tool proxy)."""

from __future__ import annotations

import json
from typing import Any


def test_invoke_tool_returns_json_error_for_unknown_tool():
    from market_analyst.mcp_server.server import invoke_tool

    out = invoke_tool("does_not_exist", {})
    payload = json.loads(out)
    assert "error" in payload
    assert "does_not_exist" in payload["error"]


def test_invoke_tool_get_stock_snapshot_returns_json(mocker):
    """The sidecar's tool entry point should produce the same JSON envelope
    callers would get from the LangChain tool directly."""
    mock_ticker_cls = mocker.patch("market_analyst.tools.stock.yf.Ticker")
    mock_ticker = mock_ticker_cls.return_value
    mock_ticker.info = {
        "currentPrice": 100.0,
        "regularMarketChangePercent": 1.0,
        "regularMarketVolume": 1_000_000,
        "marketCap": 1e12,
        "trailingPE": 20.0,
    }
    mock_ticker.fast_info = {"lastPrice": 100.0}

    from market_analyst.mcp_server.server import invoke_tool

    out = invoke_tool("get_stock_snapshot", {"ticker": "AAPL"})
    payload = json.loads(out)
    assert payload["ticker"] == "AAPL"
    assert payload["price"] == 100.0


def test_invoke_tool_propagates_validation_errors(mocker):
    """Pydantic input validation errors should land in the JSON envelope, not crash."""
    from market_analyst.mcp_server.server import invoke_tool

    out = invoke_tool("get_stock_snapshot", {"ticker": "123BAD"})
    payload: dict[str, Any] = json.loads(out)
    assert "Invalid ticker format: 123BAD" in payload["error"]


def test_tool_table_has_expected_entries():
    """Document the curated MCP surface so regressions are loud."""
    from market_analyst.mcp_server.server import TOOL_TABLE

    assert set(TOOL_TABLE.keys()) == {
        "get_stock_snapshot",
        "get_price_history",
        "get_financials",
        "search_news",
        "search_competitors",
    }


def test_http_defaults_to_loopback(mocker, monkeypatch):
    from market_analyst.mcp_server import run

    app = mocker.patch("market_analyst.mcp_server.server.build_server").return_value
    start = mocker.patch("uvicorn.run")
    monkeypatch.setenv("MCP_HTTP_TOKEN", "a" * 32)
    run(transport="http")
    app.streamable_http_app.assert_called_once_with(host="127.0.0.1")
    start.assert_called_once_with(app.streamable_http_app.return_value, host="127.0.0.1", port=8765)


def test_http_authentication(monkeypatch):
    import pytest
    from starlette.testclient import TestClient

    from market_analyst.mcp_server.server import authenticated_http_app, build_server

    monkeypatch.delenv("MCP_HTTP_TOKEN", raising=False)
    server = build_server()
    with pytest.raises(ValueError, match="MCP_HTTP_TOKEN"):
        authenticated_http_app(server, "127.0.0.1")
    monkeypatch.setenv("MCP_HTTP_TOKEN", "a" * 32)
    with TestClient(authenticated_http_app(server, "127.0.0.1")) as client:
        assert client.get("/mcp").status_code == 401
        assert client.get("/mcp", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/missing", headers={"Authorization": "Bearer " + "a" * 32}).status_code == 404


def test_real_stdio_negotiates_pinned_read_only_surface():
    import os
    import sys

    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def check():
        server = StdioServerParameters(
            command=sys.executable, args=["-m", "market_analyst.mcp_server"], env={"PATH": os.environ["PATH"], "MCP_TRANSPORT": "stdio"}
        )
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                initialized = await session.initialize()
                assert initialized.protocol_version == "2025-11-25"
                assert initialized.capabilities.tools is not None
                names = {tool.name for tool in (await session.list_tools()).tools}
                assert names == {"get_stock_snapshot", "get_price_history", "get_financials", "search_news", "search_competitors"}
                assert "execute_trade" not in names
                result = await session.call_tool("get_stock_snapshot", {"ticker": "invalid!"})
                assert result.is_error

    anyio.run(check)
