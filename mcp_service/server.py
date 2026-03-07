"""
Yahoo Finance MCP Service for Investment Research Copilot.

Endpoints:
- POST /route     — Tool routing using fine-tuned model
- POST /research  — Full research pipeline (route + fetch + memo)
- GET  /health    — Health check
"""

import json
from pathlib import Path

from flask import Flask, request, jsonify

from tools import YahooFinanceTools
from cache import ResponseCache

app = Flask(__name__)
cache = ResponseCache(cache_dir=Path(__file__).parent / "cache")
yf_tools = YahooFinanceTools()

# Lazy-loaded model
_router = None


def get_router():
    global _router
    if _router is None:
        from inference import ToolRouter
        _router = ToolRouter()
    return _router


TOOL_MAP = {
    "get_price_history": yf_tools.get_price_history,
    "get_fundamentals": yf_tools.get_fundamentals,
    "get_news": yf_tools.get_news,
    "get_analyst_recommendations": yf_tools.get_analyst_recommendations,
    "get_income_statement": yf_tools.get_income_statement,
}


def execute_tools(ticker: str, tools: list, time_range: str, max_calls: int) -> dict:
    """Execute MCP tools with budget enforcement and caching."""
    results = {}
    call_log = []
    calls_made = 0

    for tool_name in tools:
        if calls_made >= max_calls:
            call_log.append({"tool": tool_name, "skipped": "budget_exceeded"})
            break

        params = {"ticker": ticker}
        if tool_name == "get_price_history":
            params["period"] = time_range

        # Check cache
        cached = cache.get(tool_name, params)
        if cached is not None:
            results[tool_name] = {"data": cached, "cached": True}
            call_log.append({"tool": tool_name, "cached": True})
            calls_made += 1
            continue

        # Execute
        fn = TOOL_MAP.get(tool_name)
        if not fn:
            call_log.append({"tool": tool_name, "error": "unknown_tool"})
            continue

        try:
            data = fn(**params)
            cache.set(tool_name, params, data)
            results[tool_name] = {"data": data, "cached": False}
            call_log.append({"tool": tool_name, "cached": False})
        except Exception as e:
            results[tool_name] = {"error": str(e)}
            call_log.append({"tool": tool_name, "error": str(e)})

        calls_made += 1

    return results, call_log, calls_made


def generate_memo(ticker: str, results: dict) -> str:
    """Generate a research memo with citation markers."""
    parts = [f"# Investment Research Memo: {ticker}\n"]
    cit_idx = 1
    citations = []

    # Price
    pr = results.get("get_price_history", {})
    if "error" not in pr and "data" in pr:
        d = pr["data"]
        parts.append(f"## Price Performance [{cit_idx}]")
        if d.get("current_price") is not None:
            parts.append(f"- **Current Price**: ${d['current_price']:.2f} [{cit_idx}]")
        if d.get("period_return") is not None:
            parts.append(f"- **Period Return**: {d['period_return']:+.1%} [{cit_idx}]")
        if d.get("high") is not None:
            parts.append(f"- **Period High**: ${d['high']:.2f} [{cit_idx}]")
        if d.get("low") is not None:
            parts.append(f"- **Period Low**: ${d['low']:.2f} [{cit_idx}]")
        citations.append(f"[{cit_idx}] get_price_history(ticker=\"{ticker}\")")
        cit_idx += 1
        parts.append("")

    # Fundamentals
    fu = results.get("get_fundamentals", {})
    if "error" not in fu and "data" in fu:
        d = fu["data"]
        parts.append(f"## Fundamentals [{cit_idx}]")
        for key, label in [("pe_ratio", "P/E Ratio"), ("forward_pe", "Forward P/E"),
                           ("eps", "EPS"), ("market_cap", "Market Cap"),
                           ("dividend_yield", "Dividend Yield"), ("beta", "Beta")]:
            val = d.get(key)
            if val is not None:
                if key == "market_cap":
                    fmt = f"${val/1e12:.2f}T" if val >= 1e12 else f"${val/1e9:.2f}B"
                    parts.append(f"- **{label}**: {fmt} [{cit_idx}]")
                elif key == "dividend_yield":
                    parts.append(f"- **{label}**: {val:.2%} [{cit_idx}]")
                else:
                    parts.append(f"- **{label}**: {val:.2f} [{cit_idx}]")
            else:
                parts.append(f"- **{label}**: N/A (data unavailable) [{cit_idx}]")
        citations.append(f"[{cit_idx}] get_fundamentals(ticker=\"{ticker}\")")
        cit_idx += 1
        parts.append("")

    # News
    nw = results.get("get_news", {})
    if "error" not in nw and "data" in nw:
        d = nw["data"]
        articles = d.get("articles", [])
        if articles:
            parts.append(f"## Recent Catalysts [{cit_idx}]")
            for a in articles[:5]:
                parts.append(f"- {a.get('title', 'N/A')} ({a.get('publisher', '')}) [{cit_idx}]")
            citations.append(f"[{cit_idx}] get_news(ticker=\"{ticker}\")")
            cit_idx += 1
            parts.append("")

    # Analyst
    ar = results.get("get_analyst_recommendations", {})
    if "error" not in ar and "data" in ar:
        d = ar["data"]
        if d.get("recommendation"):
            parts.append(f"## Analyst Consensus [{cit_idx}]")
            parts.append(f"- **Recommendation**: {d['recommendation']} [{cit_idx}]")
            if d.get("target_mean_price") is not None:
                parts.append(f"- **Mean Target**: ${d['target_mean_price']:.2f} [{cit_idx}]")
            if d.get("number_of_analysts") is not None:
                parts.append(f"- **Analysts**: {d['number_of_analysts']} [{cit_idx}]")
            citations.append(f"[{cit_idx}] get_analyst_recommendations(ticker=\"{ticker}\")")
            cit_idx += 1
            parts.append("")

    # Income Statement
    ic = results.get("get_income_statement", {})
    if "error" not in ic and "data" in ic:
        d = ic["data"]
        if d.get("total_revenue") is not None:
            parts.append(f"## Financial Summary [{cit_idx}]")
            rev = d["total_revenue"]
            parts.append(f"- **Revenue**: ${rev/1e9:.2f}B [{cit_idx}]" if rev >= 1e9
                        else f"- **Revenue**: ${rev/1e6:.2f}M [{cit_idx}]")
            if d.get("net_income") is not None:
                ni = d["net_income"]
                parts.append(f"- **Net Income**: ${ni/1e9:.2f}B [{cit_idx}]" if abs(ni) >= 1e9
                            else f"- **Net Income**: ${ni/1e6:.2f}M [{cit_idx}]")
            if d.get("gross_margin") is not None:
                parts.append(f"- **Gross Margin**: {d['gross_margin']:.1%} [{cit_idx}]")
            citations.append(f"[{cit_idx}] get_income_statement(ticker=\"{ticker}\")")
            cit_idx += 1
            parts.append("")

    parts.append("## Citations")
    for c in citations:
        parts.append(c)

    return "\n".join(parts)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/route", methods=["POST"])
def route():
    """
    Tool routing endpoint using fine-tuned model.
    Input:  {"query": "What's Apple's P/E ratio?"}
    Output: {"intent": "valuation", "tools": [...], "ticker": "AAPL", "time_range": "1y"}
    """
    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"error": "Missing 'query' field"}), 400

    try:
        router = get_router()
        result = router.route(data["query"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/research", methods=["POST"])
def research():
    """
    Full research pipeline endpoint.
    Input: {
        "query": "...",
        "ticker": "AAPL",
        "tools": ["get_fundamentals"],
        "time_range": "6mo",
        "budget": {"max_mcp_calls": 5}
    }
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    ticker = data.get("ticker")
    if not ticker:
        return jsonify({"error": "Missing 'ticker'"}), 400

    tools = data.get("tools", list(TOOL_MAP.keys()))
    time_range = data.get("time_range", "6mo")
    max_calls = data.get("budget", {}).get("max_mcp_calls", 5)

    results, call_log, calls_made = execute_tools(ticker, tools, time_range, max_calls)
    memo = generate_memo(ticker, results)

    query = data.get("query", f"Research {ticker}")
    flywheel_entry = {
        "messages": [
            {"role": "user", "content": query},
            {"role": "assistant", "content": memo},
        ]
    }

    return jsonify({
        "memo": memo,
        "ticker": ticker,
        "tools_called": [c["tool"] for c in call_log if "skipped" not in c],
        "budget_used": calls_made,
        "budget_total": max_calls,
        "call_log": call_log,
        "flywheel_jsonl": json.dumps(flywheel_entry),
    })


@app.route("/pipeline", methods=["POST"])
def pipeline():
    """
    End-to-end pipeline: route + research in one call.
    Input: {"query": "...", "budget": {"max_mcp_calls": 5}}
    """
    data = request.get_json()
    if not data or "query" not in data:
        return jsonify({"error": "Missing 'query'"}), 400

    query = data["query"]
    max_calls = data.get("budget", {}).get("max_mcp_calls", 5)

    # Step 1: Route
    try:
        router = get_router()
        routing = router.route(query)
    except Exception as e:
        return jsonify({"error": f"Routing failed: {e}"}), 500

    # Step 2: Research
    ticker = routing.get("ticker", "UNKNOWN")
    tools = routing.get("tools", list(TOOL_MAP.keys()))
    time_range = routing.get("time_range", "6mo")

    results, call_log, calls_made = execute_tools(ticker, tools, time_range, max_calls)
    memo = generate_memo(ticker, results)

    flywheel_entry = {
        "messages": [
            {"role": "user", "content": query},
            {"role": "assistant", "content": memo},
        ]
    }

    return jsonify({
        "routing": routing,
        "memo": memo,
        "ticker": ticker,
        "budget_used": calls_made,
        "budget_total": max_calls,
        "call_log": call_log,
        "flywheel_jsonl": json.dumps(flywheel_entry),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
