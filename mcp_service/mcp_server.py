"""
Yahoo Finance MCP Server — exposes 5 financial data tools via stdio transport.

Uses FastMCP from the `mcp` Python SDK. Each tool fetches data from Yahoo Finance
using the `yfinance` library and returns a JSON string.

Usage:
    python mcp_server.py          # starts stdio server (used by MCP client)
"""

import json
import yfinance as yf
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("yahoo-finance")


@mcp.tool()
def get_stock_price(ticker: str, period: str = "1y") -> str:
    """Get current stock price and period performance."""
    t = yf.Ticker(ticker)
    info = t.info
    hist = t.history(period=period)
    result = {
        "ticker": ticker,
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "currency": info.get("currency", "USD"),
        "period": period,
    }
    if not hist.empty:
        result["period_high"] = round(float(hist["High"].max()), 2)
        result["period_low"] = round(float(hist["Low"].min()), 2)
        start_price = float(hist["Close"].iloc[0])
        end_price = float(hist["Close"].iloc[-1])
        result["period_return"] = round((end_price - start_price) / start_price * 100, 2)
    return json.dumps(result)


@mcp.tool()
def get_fundamentals(ticker: str) -> str:
    """Get fundamental metrics: P/E, EPS, market cap, beta, etc."""
    info = yf.Ticker(ticker).info
    return json.dumps({
        "ticker": ticker,
        "pe_ratio": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "eps": info.get("trailingEps"),
        "market_cap": info.get("marketCap"),
        "beta": info.get("beta"),
        "dividend_yield": info.get("dividendYield"),
        "52w_high": info.get("fiftyTwoWeekHigh"),
        "52w_low": info.get("fiftyTwoWeekLow"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
    })


@mcp.tool()
def get_analyst_ratings(ticker: str) -> str:
    """Get analyst recommendations and price targets."""
    t = yf.Ticker(ticker)
    info = t.info
    return json.dumps({
        "ticker": ticker,
        "recommendation": info.get("recommendationKey"),
        "target_mean": info.get("targetMeanPrice"),
        "target_high": info.get("targetHighPrice"),
        "target_low": info.get("targetLowPrice"),
        "num_analysts": info.get("numberOfAnalystOpinions"),
    })


@mcp.tool()
def get_news(ticker: str, max_items: int = 5) -> str:
    """Get recent news articles for a ticker."""
    news = yf.Ticker(ticker).news or []
    items = []
    for n in news[:max_items]:
        items.append({
            "title": n.get("title", ""),
            "publisher": n.get("publisher", ""),
            "link": n.get("link", ""),
            "published": n.get("providerPublishTime", ""),
        })
    return json.dumps({"ticker": ticker, "news": items})


@mcp.tool()
def get_income_statement(ticker: str) -> str:
    """Get latest income statement: revenue, net income, margins."""
    t = yf.Ticker(ticker)
    inc = t.income_stmt
    if inc is None or inc.empty:
        return json.dumps({"ticker": ticker, "error": "No income statement data"})
    latest = inc.iloc[:, 0]
    revenue = latest.get("Total Revenue")
    net_income = latest.get("Net Income")
    result = {
        "ticker": ticker,
        "fiscal_date": str(inc.columns[0].date()) if hasattr(inc.columns[0], "date") else str(inc.columns[0]),
        "revenue": int(revenue) if revenue else None,
        "net_income": int(net_income) if net_income else None,
    }
    if revenue and net_income:
        result["net_margin"] = round(float(net_income) / float(revenue) * 100, 2)
    return json.dumps(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
