# n8n Workflow Setup Guide

## Prerequisites

- n8n installed locally or via Docker
- Python MCP service running on `localhost:5001`
- Fine-tuned Qwen model adapters at `fine_tuning/model/lora_adapter/`
- Python packages: `pip install -r requirements.txt` (includes `mcp[cli]>=1.6.0`)

## Architecture

```
n8n Webhook (POST)
  |
  v
Flask API (localhost:5001)
  |
  +-- /route   -> Fine-tuned Qwen2.5 + LoRA -> Structured JSON routing
  +-- /research -> MCP Client -> MCP Server (stdio) -> Yahoo Finance (yfinance)
                                    |
                                    +-> get_stock_price
                                    +-> get_fundamentals
                                    +-> get_analyst_ratings
                                    +-> get_news
                                    +-> get_income_statement
```

The Yahoo Finance data is accessed via the **Model Context Protocol (MCP)**:
- `mcp_service/mcp_server.py` — MCP Server exposing 5 Yahoo Finance tools (stdio transport)
- `mcp_service/tools.py` — MCP Client connecting via `mcp` Python SDK
- Communication follows the standard MCP stdio protocol

## Quick Start

### 1. Start the API Service (with MCP backend)

```bash
conda activate fintech-copilot
cd mcp_service
python server.py
```

The service runs on `http://127.0.0.1:5001`. Verify: `curl http://127.0.0.1:5001/health`

When a request hits `/research`, the Flask API spawns an MCP client that connects to the MCP server via stdio, calls the appropriate Yahoo Finance tools, and returns structured results.

### 2. Start n8n

```bash
# Via npx
npx n8n

# Or via Docker
docker run -it --rm --name n8n -p 5678:5678 \
  --add-host=host.docker.internal:host-gateway \
  n8nio/n8n
```

Note: If using Docker, change `127.0.0.1:5001` to `host.docker.internal:5001` in the workflow HTTP Request nodes.

### 3. Import the Workflow

1. Open n8n at `http://localhost:5678`
2. Go to **Workflows** > **Import from File**
3. Select `workflow.json`
4. **Activate** the workflow (toggle in top-right corner)

### 4. Test

```bash
curl -X POST http://localhost:5678/webhook/research -H "Content-Type: application/json" -d '{"query": "What is Apple P/E ratio?", "scenario": "valuation", "symbol": "AAPL"}'
```

## Workflow Nodes

```
Webhook (POST /webhook/research)
  -> Route Query (POST /route) — fine-tuned Qwen for tool selection
  -> Run Research Pipeline (POST /research) — MCP tools + memo generation
  -> Has Memo? (budget_used > 0)
     -> True:  Respond Success (memo + routing + flywheel JSONL)
     -> False: Respond Error
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/route` | POST | Tool routing via fine-tuned model |
| `/research` | POST | MCP tool execution + memo generation |
| `/pipeline` | POST | Combined route + research (one call) |

## Testing Without n8n

```bash
# Route only
curl -X POST http://127.0.0.1:5001/route -H "Content-Type: application/json" -d '{"query": "What is Tesla stock price?"}'

# Full pipeline (route + MCP tools + memo)
curl -X POST http://127.0.0.1:5001/pipeline -H "Content-Type: application/json" -d '{"query": "Full analysis of Nvidia", "budget": {"max_mcp_calls": 5}}'
```
