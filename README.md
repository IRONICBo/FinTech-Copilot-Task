# Financial NLP Fine-Tuning & Investment Research Copilot

Fine-tune **Qwen2.5** (0.5B / 7B) with LoRA for **tool routing & intent classification**, integrated into an n8n + Yahoo Finance MCP workflow. Training metrics logged via **wandb**.

> Full documentation: [docs/full-documentation.md](docs/full-documentation.md)

## Architecture

```
User Query ("What's Apple's P/E ratio?")
  |
  +-- [n8n Webhook] ---------------------------------> Receive & orchestrate
  |
  +-- [Fine-tuned Qwen2.5 + LoRA]  (/route)  -------> Route to correct tools
  |     {"intent": "valuation", "tools": ["get_fundamentals"], "ticker": "AAPL"}
  |
  +-- [Yahoo Finance MCP Server]  (stdio transport) -> Fetch real market data
  |     MCP Client <-> MCP Server (5 tools via Model Context Protocol)
  |
  +-- [Memo Generator + Flywheel]  (/research) ------> Markdown memo + JSONL
```

## MCP Integration

The system uses the **Model Context Protocol (MCP)** for Yahoo Finance data access:

- **MCP Server** (`mcp_service/mcp_server.py`): Exposes 5 financial tools via stdio transport
- **MCP Client** (`mcp_service/tools.py`): Connects to server using `mcp` Python SDK
- **Transport**: stdio (standard input/output), following the MCP specification

| MCP Tool | Description |
|----------|-------------|
| `get_stock_price` | Current price + period performance |
| `get_fundamentals` | P/E, EPS, market cap, beta, etc. |
| `get_analyst_ratings` | Recommendations + price targets |
| `get_news` | Recent news articles |
| `get_income_statement` | Revenue, net income, margins |

## Supported Models

| Model | Params | Trainable (LoRA) | Batch Size | Precision |
|-------|--------|------------------|------------|-----------|
| Qwen2.5-0.5B-Instruct | 494M | 1.08M (0.22%) | 4 | float32 |
| Qwen2.5-7B-Instruct | 7.6B | ~18M (~0.24%) | 2 | bfloat16 (CUDA) / float32 (MPS) |

## Key Results (0.5B)

| Metric | Zero-shot | Fine-tuned | Improvement |
|--------|-----------|------------|-------------|
| Tool Selection | 33.5% | **100.0%** | +66.5% |
| Ticker Extraction | 71.0% | **100.0%** | +29.0% |
| Intent Classification | 0.0% | **100.0%** | +100.0% |

- Dataset: 1000 synthetic samples, 2 epochs, **225s training** on Apple MPS

## Quick Start

```bash
# Setup
conda activate fintech-copilot
pip install -r requirements.txt

# Train (default: 0.5B with wandb)
python fine_tuning/data/generate_dataset.py
python fine_tuning/train.py

# Evaluate (auto-detects model from adapter config)
python fine_tuning/evaluate.py

# Demo (standalone, no n8n needed)
python demo/run_demo.py

# Start API service with MCP backend (for n8n integration)
python mcp_service/server.py
```

## Project Structure

```
fine_tuning/          Core: dataset gen, LoRA training, before/after eval
mcp_service/
  ├── server.py       Flask API: /route, /research, /pipeline endpoints
  ├── mcp_server.py   Yahoo Finance MCP Server (stdio transport)
  ├── tools.py        MCP Client: connects to MCP server via stdio
  ├── inference.py    Fine-tuned model loading & inference
  └── cache.py        File-based response caching with TTL
n8n/                  Exported n8n workflow JSON + setup guide
demo/                 5 end-to-end demos + generated memos + JSONL flywheel
eval/                 Evaluation results + publication-quality figures
slides/               Beamer presentation (PDF)
docs/                 Detailed documentation
```

See [docs/full-documentation.md](docs/full-documentation.md) for complete details on architecture, training, evaluation, API reference, and more.
