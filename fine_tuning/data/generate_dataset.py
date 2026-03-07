"""
Generate synthetic tool routing & intent classification dataset.
Maps user queries to: intent, tools to call, ticker, time_range.
"""

import json
import random
from pathlib import Path

TICKERS = {
    "Apple": "AAPL", "Google": "GOOGL", "Microsoft": "MSFT", "Amazon": "AMZN",
    "Tesla": "TSLA", "Meta": "META", "Nvidia": "NVDA", "Netflix": "NFLX",
    "AMD": "AMD", "Intel": "INTC", "Salesforce": "CRM", "Disney": "DIS",
    "Nike": "NKE", "Coca-Cola": "KO", "Walmart": "WMT", "JPMorgan": "JPM",
    "Goldman Sachs": "GS", "Bank of America": "BAC", "Visa": "V",
    "PayPal": "PYPL", "Uber": "UBER", "Boeing": "BA", "Ford": "F",
    "Exxon": "XOM", "Pfizer": "PFE", "Alibaba": "BABA", "Costco": "COST",
    "Palantir": "PLTR", "Coinbase": "COIN", "Spotify": "SPOT",
    "Shopify": "SHOP", "Zoom": "ZM", "Snap": "SNAP",
}

# Also allow direct ticker references
DIRECT_TICKERS = list(TICKERS.values())

TIME_RANGES = ["1mo", "3mo", "6mo", "1y", "2y", "ytd"]
TIME_ALIASES = {
    "1 month": "1mo", "3 months": "3mo", "6 months": "6mo",
    "one month": "1mo", "three months": "3mo", "six months": "6mo",
    "1 year": "1y", "2 years": "2y", "year to date": "ytd",
    "past month": "1mo", "past quarter": "3mo", "past year": "1y",
    "last month": "1mo", "last 3 months": "3mo", "last 6 months": "6mo",
    "last year": "1y", "this year": "ytd",
}

# Intent templates: (intent, tools, query_templates, time_range_relevant)
INTENT_CONFIGS = [
    {
        "intent": "price_check",
        "tools": ["get_price_history"],
        "templates": [
            "What is {company}'s current stock price?",
            "Show me {company} stock chart for the {time}",
            "How has {company} performed over the {time}?",
            "{company} price history {time}",
            "Show {ticker} stock price",
            "What's the price of {ticker}?",
            "{company} stock performance",
            "Pull up {company} chart",
            "How is {ticker} doing today?",
            "Check {company} stock price for me",
            "{ticker} price trend over {time}",
            "What's {company} trading at?",
            "Give me {ticker} price data",
            "Show me how {company} stock has moved in the {time}",
        ],
        "time_relevant": True,
    },
    {
        "intent": "valuation",
        "tools": ["get_fundamentals"],
        "templates": [
            "What is {company}'s P/E ratio?",
            "Show me {company} fundamentals",
            "{company} valuation metrics",
            "What's the market cap of {ticker}?",
            "Is {company} overvalued?",
            "{ticker} EPS and P/E",
            "Get {company} fundamental data",
            "What's {company}'s dividend yield?",
            "{company} key financial ratios",
            "Show me {ticker} valuation",
            "What is {company}'s beta?",
            "{ticker} market cap",
        ],
        "time_relevant": False,
    },
    {
        "intent": "news_lookup",
        "tools": ["get_news"],
        "templates": [
            "What's the latest news on {company}?",
            "Any recent news about {ticker}?",
            "{company} news today",
            "What happened with {company} recently?",
            "Show me {company} headlines",
            "Latest {ticker} news",
            "Any catalysts for {company}?",
            "What's going on with {company}?",
            "Recent developments at {company}",
            "{company} in the news",
            "Breaking news about {ticker}",
            "Tell me what's new with {company}",
        ],
        "time_relevant": False,
    },
    {
        "intent": "analyst_view",
        "tools": ["get_analyst_recommendations"],
        "templates": [
            "What do analysts say about {company}?",
            "{company} analyst recommendations",
            "Is {ticker} a buy or sell?",
            "What's the analyst target price for {company}?",
            "{company} analyst rating",
            "Should I buy {company} stock?",
            "What's the consensus on {ticker}?",
            "Analyst opinion on {company}",
            "{ticker} price target",
            "Wall Street rating for {company}",
            "What are analysts recommending for {ticker}?",
        ],
        "time_relevant": False,
    },
    {
        "intent": "financial_analysis",
        "tools": ["get_income_statement"],
        "templates": [
            "Show me {company}'s revenue and earnings",
            "{company} income statement",
            "What was {ticker}'s net income?",
            "{company} quarterly earnings",
            "How much revenue does {company} make?",
            "{ticker} profit margins",
            "Show me {company} financial statements",
            "{company} earnings report",
            "What are {ticker}'s gross margins?",
            "{company} revenue growth",
        ],
        "time_relevant": False,
    },
    {
        "intent": "full_research",
        "tools": ["get_price_history", "get_fundamentals", "get_news",
                  "get_analyst_recommendations", "get_income_statement"],
        "templates": [
            "Give me a full research report on {company}",
            "Comprehensive analysis of {ticker}",
            "I need a complete investment memo for {company}",
            "Do a deep dive on {company} stock",
            "Full analysis of {company} including price, fundamentals, and news",
            "Research {company} thoroughly",
            "Investment research memo for {ticker}",
            "Analyze {company} from all angles",
            "Generate a research report on {company}",
            "Everything you can tell me about {ticker} stock",
            "Complete {company} stock analysis",
            "Prepare an investment brief on {company}",
        ],
        "time_relevant": True,
    },
    {
        "intent": "price_and_valuation",
        "tools": ["get_price_history", "get_fundamentals"],
        "templates": [
            "Show me {company}'s price performance and valuation",
            "{ticker} price and P/E ratio",
            "How has {company} stock done and what's the valuation?",
            "{company} stock price and fundamentals",
            "Compare {company} price trend with its valuation metrics",
            "Price and key metrics for {ticker}",
            "{company} stock overview with fundamentals",
        ],
        "time_relevant": True,
    },
    {
        "intent": "news_and_price",
        "tools": ["get_news", "get_price_history"],
        "templates": [
            "What's happening with {company} stock and any recent news?",
            "{company} price movement and news",
            "Why is {ticker} moving? Show me news and price",
            "Show me {company} recent price action and headlines",
            "{ticker} news and stock performance",
            "What's driving {company}'s stock price?",
        ],
        "time_relevant": True,
    },
    {
        "intent": "earnings_and_analyst",
        "tools": ["get_income_statement", "get_analyst_recommendations"],
        "templates": [
            "Show me {company} earnings and analyst views",
            "{ticker} earnings report and analyst recommendations",
            "What do analysts think about {company}'s earnings?",
            "{company} financial results and Wall Street opinion",
            "Earnings and analyst consensus for {ticker}",
        ],
        "time_relevant": False,
    },
]

SYSTEM_PROMPT = (
    "You are a financial tool router. Given a user query about stocks or investments, "
    "output a JSON object with: intent (string), tools (list of tool names to call), "
    "ticker (stock symbol), time_range (period string).\n"
    "Available tools: get_price_history, get_fundamentals, get_news, "
    "get_analyst_recommendations, get_income_statement"
)


def generate_sample(seed_val=None):
    """Generate a single training sample."""
    if seed_val is not None:
        random.seed(seed_val)

    config = random.choice(INTENT_CONFIGS)
    template = random.choice(config["templates"])

    # Pick company
    company_name = random.choice(list(TICKERS.keys()))
    ticker = TICKERS[company_name]

    # Pick time range
    if config["time_relevant"]:
        if random.random() < 0.3:
            time_alias = random.choice(list(TIME_ALIASES.keys()))
            time_range = TIME_ALIASES[time_alias]
        else:
            time_range = random.choice(TIME_RANGES)
            time_alias = time_range
    else:
        time_range = "1y"  # default
        time_alias = ""

    # Format query
    query = template.format(
        company=company_name,
        ticker=ticker,
        time=time_alias if time_alias else "past year",
    )

    # Build expected output
    output = {
        "intent": config["intent"],
        "tools": config["tools"],
        "ticker": ticker,
        "time_range": time_range,
    }

    return {
        "system": SYSTEM_PROMPT,
        "query": query,
        "response": json.dumps(output),
        "intent": config["intent"],
        "tools": config["tools"],
        "ticker": ticker,
    }


def generate_dataset(num_samples=1000, seed=42):
    """Generate full dataset."""
    random.seed(seed)
    samples = []

    for i in range(num_samples):
        sample = generate_sample()
        samples.append(sample)

    random.shuffle(samples)

    split_idx = int(len(samples) * 0.8)
    train_data = samples[:split_idx]
    test_data = samples[split_idx:]

    return train_data, test_data


def main():
    train_data, test_data = generate_dataset(num_samples=1000)

    output_dir = Path(__file__).parent

    with open(output_dir / "train.json", "w") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)

    with open(output_dir / "test.json", "w") as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)

    # Save intent/tool lists for reference
    all_intents = sorted(set(s["intent"] for s in train_data + test_data))
    all_tools = ["get_price_history", "get_fundamentals", "get_news",
                 "get_analyst_recommendations", "get_income_statement"]

    with open(output_dir / "metadata.json", "w") as f:
        json.dump({
            "system_prompt": SYSTEM_PROMPT,
            "intents": all_intents,
            "tools": all_tools,
            "tickers": TICKERS,
        }, f, indent=2)

    print(f"Generated {len(train_data)} train, {len(test_data)} test samples")
    print(f"Intents: {all_intents}")
    print(f"\nSample entries:")
    for s in train_data[:5]:
        print(f"  Q: '{s['query']}'")
        print(f"  A: {s['response']}\n")


if __name__ == "__main__":
    main()
