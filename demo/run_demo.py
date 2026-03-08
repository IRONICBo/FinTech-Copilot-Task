"""
End-to-end demo runner for the FinTech Copilot.

Runs demo scenarios that:
1. Use the fine-tuned Qwen model for tool routing / intent classification
2. Fetch market data via Yahoo Finance tools
3. Generate research memos with citations
4. Output JSONL data flywheel entries

Can run standalone (without n8n) for demonstration purposes.
"""

import json
import sys
from pathlib import Path
from datetime import datetime

# Add parent dirs to path
sys.path.insert(0, str(Path(__file__).parent.parent / "mcp_service"))
sys.path.insert(0, str(Path(__file__).parent.parent / "fine_tuning"))

from tools import YahooFinanceTools
from cache import ResponseCache

DEMO_DIR = Path(__file__).parent
OUTPUT_DIR = DEMO_DIR / "demo_outputs"
FLYWHEEL_PATH = DEMO_DIR / "flywheel.jsonl"

# Demo scenarios — first 3 test the tool routing task specifically
DEMO_SCENARIOS = [
    {
        "name": "Tool Routing - Price Check",
        "description": "Tests routing: price query -> get_price_history only",
        "query": "How has Tesla stock performed over the last 3 months?",
        "expected_intent": "price_check",
        "expected_tools": ["get_price_history"],
        "expected_ticker": "TSLA",
        "budget": 5,
        "tests_routing": True,
    },
    {
        "name": "Tool Routing - Valuation Query",
        "description": "Tests routing: valuation query -> get_fundamentals only",
        "query": "What is Apple's P/E ratio and market cap?",
        "expected_intent": "valuation",
        "expected_tools": ["get_fundamentals"],
        "expected_ticker": "AAPL",
        "budget": 5,
        "tests_routing": True,
    },
    {
        "name": "Tool Routing - Multi-tool Research",
        "description": "Tests routing: broad query -> multiple tools",
        "query": "Give me a full research report on Nvidia",
        "expected_intent": "full_research",
        "expected_tools": ["get_price_history", "get_fundamentals", "get_news",
                          "get_analyst_recommendations", "get_income_statement"],
        "expected_ticker": "NVDA",
        "budget": 5,
        "tests_routing": True,
    },
    {
        "name": "Tool Routing - News Only",
        "description": "Tests routing: news query -> get_news only",
        "query": "What's the latest news on Microsoft?",
        "expected_intent": "news_lookup",
        "expected_tools": ["get_news"],
        "expected_ticker": "MSFT",
        "budget": 5,
        "tests_routing": True,
    },
    {
        "name": "Budget-Limited Research",
        "description": "Tests budget enforcement with only 2 calls",
        "query": "Comprehensive analysis of Amazon stock",
        "expected_intent": "full_research",
        "expected_tools": ["get_price_history", "get_fundamentals", "get_news",
                          "get_analyst_recommendations", "get_income_statement"],
        "expected_ticker": "AMZN",
        "budget": 2,
        "tests_routing": False,
    },
]


def run_routing(query: str) -> dict:
    """Run tool routing using the fine-tuned model."""
    try:
        from inference import ToolRouter
        router = ToolRouter()
        return router.route(query)
    except Exception as e:
        print(f"  [WARNING] Model not available ({e}), using fallback")
        return None


def execute_tools(ticker, tools, time_range, max_calls):
    """Execute Yahoo Finance tools with budget."""
    yf_tools = YahooFinanceTools()
    cache_instance = ResponseCache(cache_dir=DEMO_DIR / "cache")

    tool_map = {
        "get_price_history": yf_tools.get_price_history,
        "get_fundamentals": yf_tools.get_fundamentals,
        "get_news": yf_tools.get_news,
        "get_analyst_recommendations": yf_tools.get_analyst_recommendations,
        "get_income_statement": yf_tools.get_income_statement,
    }

    results = {}
    call_log = []
    calls_made = 0

    for tool_name in tools:
        if calls_made >= max_calls:
            print(f"    [BUDGET] Skipping {tool_name} ({calls_made}/{max_calls})")
            break

        params = {"ticker": ticker}
        if tool_name == "get_price_history":
            params["period"] = time_range

        cached = cache_instance.get(tool_name, params)
        if cached is not None:
            results[tool_name] = {"data": cached, "cached": True}
            call_log.append({"tool": tool_name, "cached": True})
            print(f"    [CACHE] {tool_name}")
            calls_made += 1
            continue

        try:
            data = tool_map[tool_name](**params)
            cache_instance.set(tool_name, params, data)
            results[tool_name] = {"data": data, "cached": False}
            call_log.append({"tool": tool_name, "cached": False})
            print(f"    [OK]    {tool_name}")
        except Exception as e:
            results[tool_name] = {"error": str(e)}
            call_log.append({"tool": tool_name, "error": str(e)})
            print(f"    [ERROR] {tool_name}: {e}")

        calls_made += 1

    return results, call_log, calls_made


def generate_memo(ticker, results):
    """Generate research memo with citations."""
    parts = [f"# Investment Research Memo: {ticker}\n"]
    cit = 1
    refs = []

    for tool_name, display_name, formatter in [
        ("get_price_history", "Price Performance", lambda d, c: [
            f"- **Current Price**: ${d['current_price']:.2f} [{c}]" if d.get("current_price") else None,
            f"- **Period Return**: {d['period_return']:+.1%} [{c}]" if d.get("period_return") else None,
            f"- **Period High**: ${d['high']:.2f} [{c}]" if d.get("high") else None,
            f"- **Period Low**: ${d['low']:.2f} [{c}]" if d.get("low") else None,
        ]),
        ("get_fundamentals", "Fundamentals", lambda d, c: [
            f"- **P/E Ratio**: {d['pe_ratio']:.2f} [{c}]" if d.get("pe_ratio") else f"- **P/E Ratio**: N/A [{c}]",
            f"- **EPS**: {d['eps']:.2f} [{c}]" if d.get("eps") else f"- **EPS**: N/A [{c}]",
            f"- **Market Cap**: ${d['market_cap']/1e9:.1f}B [{c}]" if d.get("market_cap") and d["market_cap"] >= 1e9
                else (f"- **Market Cap**: ${d['market_cap']/1e6:.1f}M [{c}]" if d.get("market_cap") else f"- **Market Cap**: N/A [{c}]"),
            f"- **Dividend Yield**: {d['dividend_yield']:.2%} [{c}]" if d.get("dividend_yield") else None,
            f"- **Beta**: {d['beta']:.2f} [{c}]" if d.get("beta") else None,
        ]),
        ("get_news", "Recent Catalysts", lambda d, c: [
            f"- {a.get('title', 'N/A')} ({a.get('publisher', '')}) [{c}]"
            for a in d.get("articles", [])[:5]
        ]),
        ("get_analyst_recommendations", "Analyst Consensus", lambda d, c: [
            f"- **Recommendation**: {d['recommendation']} [{c}]" if d.get("recommendation") else None,
            f"- **Mean Target**: ${d['target_mean_price']:.2f} [{c}]" if d.get("target_mean_price") else None,
            f"- **Analysts**: {d['number_of_analysts']} [{c}]" if d.get("number_of_analysts") else None,
        ]),
        ("get_income_statement", "Financial Summary", lambda d, c: [
            f"- **Revenue**: ${d['total_revenue']/1e9:.1f}B [{c}]" if d.get("total_revenue") and d["total_revenue"] >= 1e9
                else (f"- **Revenue**: ${d['total_revenue']/1e6:.1f}M [{c}]" if d.get("total_revenue") else None),
            f"- **Net Income**: ${d['net_income']/1e9:.1f}B [{c}]" if d.get("net_income") and abs(d["net_income"]) >= 1e9
                else (f"- **Net Income**: ${d['net_income']/1e6:.1f}M [{c}]" if d.get("net_income") else None),
            f"- **Gross Margin**: {d['gross_margin']:.1%} [{c}]" if d.get("gross_margin") else None,
        ]),
    ]:
        r = results.get(tool_name, {})
        if "error" in r or "data" not in r:
            continue
        d = r["data"]
        lines = [l for l in formatter(d, cit) if l]
        if lines:
            parts.append(f"## {display_name} [{cit}]")
            parts.extend(lines)
            refs.append(f"[{cit}] {tool_name}(ticker=\"{ticker}\")")
            cit += 1
            parts.append("")

    parts.append("## Citations")
    parts.extend(refs)
    return "\n".join(parts)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FinTech Copilot - Demo Runner")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)

    flywheel_entries = []

    for i, scenario in enumerate(DEMO_SCENARIOS, 1):
        print(f"\n{'='*70}")
        print(f"Demo {i}/{len(DEMO_SCENARIOS)}: {scenario['name']}")
        print(f"  {scenario['description']}")
        print(f"  Query: \"{scenario['query']}\"")
        print("-" * 70)

        # Step 1: Tool Routing
        print("\n  [Step 1] Tool Routing (fine-tuned Qwen model)")
        routing = run_routing(scenario["query"])

        if routing:
            print(f"    Intent:     {routing.get('intent', '?')}")
            print(f"    Tools:      {routing.get('tools', [])}")
            print(f"    Ticker:     {routing.get('ticker', '?')}")
            print(f"    Time Range: {routing.get('time_range', '?')}")

            if scenario["tests_routing"]:
                tools_correct = sorted(routing.get("tools", [])) == sorted(scenario["expected_tools"])
                ticker_correct = routing.get("ticker") == scenario["expected_ticker"]
                print(f"    Tools Match:  {'CORRECT' if tools_correct else 'MISMATCH'} "
                      f"(expected: {scenario['expected_tools']})")
                print(f"    Ticker Match: {'CORRECT' if ticker_correct else 'MISMATCH'} "
                      f"(expected: {scenario['expected_ticker']})")

            ticker = routing.get("ticker", scenario["expected_ticker"])
            tools = routing.get("tools", scenario["expected_tools"])
            time_range = routing.get("time_range", "6mo")
        else:
            # Fallback to expected values
            ticker = scenario["expected_ticker"]
            tools = scenario["expected_tools"]
            time_range = "6mo"
            print(f"    [Fallback] Using expected: {ticker}, {tools}")

        # Step 2: Execute Tools
        print(f"\n  [Step 2] Fetching Data (budget: {scenario['budget']})")
        results, call_log, calls_made = execute_tools(
            ticker, tools, time_range, scenario["budget"]
        )

        # Step 3: Generate Memo
        print(f"\n  [Step 3] Generating Memo")
        memo = generate_memo(ticker, results)
        print(f"    Budget used: {calls_made}/{scenario['budget']}")

        # Save
        safe_name = scenario["name"].replace(" ", "_").replace("-", "_").lower()
        memo_path = OUTPUT_DIR / f"memo_{safe_name}.md"
        with open(memo_path, "w") as f:
            f.write(memo)
        print(f"    Saved: {memo_path}")

        flywheel_entries.append({
            "messages": [
                {"role": "user", "content": scenario["query"]},
                {"role": "assistant", "content": memo},
            ]
        })

        # Preview
        preview = memo.split("\n")[:6]
        print("\n    --- Preview ---")
        for line in preview:
            print(f"    {line}")
        print("    ...")

    # Write JSONL
    with open(FLYWHEEL_PATH, "w") as f:
        for entry in flywheel_entries:
            f.write(json.dumps(entry) + "\n")

    print(f"\n{'='*70}")
    print(f"All demos complete!")
    print(f"  Memos:    {OUTPUT_DIR}")
    print(f"  Flywheel: {FLYWHEEL_PATH} ({len(flywheel_entries)} entries)")
    print("=" * 70)


if __name__ == "__main__":
    main()
