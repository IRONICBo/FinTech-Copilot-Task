# Financial NLP Fine-Tuning & Investment Research Copilot

## Table of Contents

- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Environment Setup](#environment-setup)
- [Part 1: Fine-Tuning (Core Objective)](#part-1-fine-tuning-core-objective)
  - [Task: Tool Routing & Intent Classification](#task-tool-routing--intent-classification)
  - [Model & LoRA Configuration](#model--lora-configuration)
  - [Dataset](#dataset)
  - [Training](#training)
  - [Evaluation: Before vs After](#evaluation-before-vs-after)
- [Part 2: n8n + MCP Workflow (Secondary Objective)](#part-2-n8n--mcp-workflow-secondary-objective)
  - [Python MCP Service](#python-mcp-service)
  - [Yahoo Finance MCP Tools](#yahoo-finance-mcp-tools)
  - [Caching & Budget Enforcement](#caching--budget-enforcement)
  - [n8n Workflow](#n8n-workflow)
- [Part 3: Output](#part-3-output)
  - [Research Memo Format](#research-memo-format)
  - [JSONL Data Flywheel](#jsonl-data-flywheel)
- [Running the Demos](#running-the-demos)
- [API Reference](#api-reference)

---

## Project Overview

This project demonstrates **practical, cost-effective LLM fine-tuning** for a specific financial NLP task, integrated into an end-to-end investment research workflow.

**Core Objective**: Fine-tune **Qwen2.5-Instruct** (0.5B or 7B) using **LoRA** (via the `peft` library) for **tool routing and intent classification** in a multi-tool investment research pipeline. Only ~**0.22%** of the model parameters are trained, using a small synthetic dataset of ~1000 samples, for just 2 epochs. Training metrics are logged to **Weights & Biases (wandb)** for experiment tracking.

**Secondary Objective**: Integrate the fine-tuned model into an **n8n + Yahoo Finance MCP** workflow that takes a user query, routes it to the correct financial data tools, gathers market data, and generates a citation-backed research memo.

---

## System Architecture

```
                          User Query
                   "What's Apple's P/E ratio?"
                              |
                              v
                 +---------------------------+
                 |  n8n Webhook (POST)       |
                 |  /webhook/research        |
                 +---------------------------+
                              |
                              v
                 +---------------------------+
                 |  [1] Fine-tuned Model     |
                 |  Qwen2.5 (0.5B/7B)+LoRA |
                 |  (POST /route)           |
                 +---------------------------+
                              |
                    Structured JSON output:
                    {
                      "intent": "valuation",
                      "tools": ["get_fundamentals"],
                      "ticker": "AAPL",
                      "time_range": "1y"
                    }
                              |
                              v
                 +---------------------------+
                 |  [2] Yahoo Finance MCP    |
                 |  Service (POST /research) |
                 |  - Budget enforcement     |
                 |  - Response caching       |
                 |  - Missing data handling  |
                 +---------------------------+
                              |
                              v
                 +---------------------------+
                 |  [3] Memo Generator       |
                 |  - Markdown with [cite]   |
                 |  - JSONL flywheel entry   |
                 +---------------------------+
                              |
                              v
                    Research Memo + JSONL
```

---

## Project Structure

```
FinTech-Copilot/
|
+-- fine_tuning/                    # CORE DELIVERABLE
|   +-- data/
|   |   +-- generate_dataset.py     # Synthetic dataset generator
|   |   +-- train.json              # 800 training samples
|   |   +-- test.json               # 200 test samples
|   |   +-- metadata.json           # Intent/tool/ticker mappings
|   +-- train.py                    # LoRA fine-tuning script (Qwen2.5 + peft)
|   +-- evaluate.py                 # Before/after comparison script
|   +-- model/
|       +-- lora_adapter/           # Saved LoRA adapter weights (~4.3 MB)
|       +-- training_metrics.json   # Training loss, runtime, param counts
|       +-- comparison.json         # Zero-shot vs fine-tuned metrics
|       +-- eval_details.json       # Per-sample evaluation details
|
+-- mcp_service/                    # Yahoo Finance MCP Integration
|   +-- server.py                   # Flask API server (port 5001)
|   +-- tools.py                    # 5 Yahoo Finance tool implementations
|   +-- cache.py                    # File-based response caching with TTL
|   +-- inference.py                # Model loading & inference wrapper
|   +-- requirements.txt
|
+-- n8n/                            # Workflow Orchestration
|   +-- workflow.json               # Exportable n8n workflow definition
|   +-- setup.md                    # n8n setup and testing guide
|
+-- demo/                           # Demo Runs & Outputs
|   +-- run_demo.py                 # Standalone end-to-end demo runner
|   +-- demo_outputs/               # 5 generated research memos (.md)
|   +-- flywheel.jsonl              # JSONL data flywheel (5 entries)
|
+-- task/                           # Requirements & Analysis
|   +-- ra-task.md                  # Original assignment requirements
|   +-- analysis.md                 # Detailed research & design document
|
+-- requirements.txt                # Python dependencies
+-- README.md                       # This file
+-- .gitignore
```

---

## Environment Setup

### Prerequisites

- Python 3.10+
- Conda or Mamba (for environment management)
- ~2 GB disk space for Qwen2.5-0.5B / ~15 GB for Qwen2.5-7B model weights

### Create Environment

```bash
# Option A: Clone from an existing env with PyTorch
conda create -n fintech-copilot --clone vllm
conda activate fintech-copilot
pip install peft datasets scikit-learn flask yfinance accelerate wandb

# Option B: Create from scratch
conda create -n fintech-copilot python=3.10 -y
conda activate fintech-copilot
pip install -r requirements.txt

# Login to wandb (one-time)
wandb login
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | >= 2.0 | Deep learning framework |
| `transformers` | >= 4.40 | Hugging Face model loading & training |
| `peft` | >= 0.10 | LoRA / parameter-efficient fine-tuning |
| `datasets` | >= 2.19 | Dataset handling |
| `scikit-learn` | >= 1.4 | Evaluation metrics |
| `accelerate` | >= 0.30 | Training acceleration |
| `wandb` | >= 0.16 | Experiment tracking & visualization |
| `flask` | >= 3.0 | REST API server |
| `yfinance` | >= 0.2.30 | Yahoo Finance data retrieval |

---

## Part 1: Fine-Tuning (Core Objective)

### Task: Tool Routing & Intent Classification

The fine-tuned model solves a **three-in-one** problem: given a user's natural language query about stocks/investments, the model outputs a structured JSON object containing:

1. **Intent** — what kind of analysis the user wants
2. **Tools** — which MCP tools should be called
3. **Parameters** — the ticker symbol and time range

#### Why This Task?

- The base Qwen2.5-0.5B model has **no knowledge of our specific MCP tool names** (`get_price_history`, `get_fundamentals`, etc.)
- Zero-shot attempts produce **hallucinated tool names**, **incorrect ticker mappings**, and **wrong intent labels**
- Even a small fine-tuned dataset (800 samples) can teach the model the exact output schema, producing a **dramatic improvement**

#### Intent Categories

| Intent | Description | Tools Called |
|--------|-------------|-------------|
| `price_check` | Quick price/performance lookup | `get_price_history` |
| `valuation` | Fundamental valuation analysis | `get_fundamentals` |
| `news_lookup` | Recent news and catalysts | `get_news` |
| `analyst_view` | Analyst opinions and price targets | `get_analyst_recommendations` |
| `financial_analysis` | Revenue/earnings deep dive | `get_income_statement` |
| `full_research` | Comprehensive research memo | All 5 tools |
| `price_and_valuation` | Price trend + fundamentals | `get_price_history`, `get_fundamentals` |
| `news_and_price` | News + price movement | `get_news`, `get_price_history` |
| `earnings_and_analyst` | Earnings + analyst views | `get_income_statement`, `get_analyst_recommendations` |

#### Example Input/Output

**Input**:
```
What is Apple's P/E ratio and recent earnings?
```

**Output**:
```json
{
  "intent": "earnings_and_analyst",
  "tools": ["get_fundamentals", "get_income_statement"],
  "ticker": "AAPL",
  "time_range": "1y"
}
```

---

### Model & LoRA Configuration

The training script supports multiple model sizes via the `--model` flag:

| Parameter | 0.5B (default) | 7B |
|-----------|---------------|-----|
| **Base Model** | `Qwen/Qwen2.5-0.5B-Instruct` | `Qwen/Qwen2.5-7B-Instruct` |
| **Total Parameters** | 494M | 7.6B |
| **Trainable Parameters** | ~1.08M | ~18M |
| **Trainable Percentage** | **0.22%** | **~0.24%** |
| **LoRA Rank (r)** | 16 | 16 |
| **LoRA Alpha** | 32 | 32 |
| **LoRA Dropout** | 0.05 | 0.05 |
| **Target Modules** | `q_proj`, `v_proj` | `q_proj`, `v_proj` |
| **Batch Size** | 4 | 2 |
| **Precision** | float32 | bfloat16 (CUDA) / float32 (MPS) |
| **Task Type** | Causal LM | Causal LM |

#### Why Two Model Sizes?

- **0.5B**: Small enough to train on CPU/MPS in minutes. Good for rapid prototyping and demonstration.
- **7B**: Significantly stronger language understanding, better generalization to unseen queries and edge cases. Requires more memory but still efficient with LoRA.

Both use the **Instruct variant** with native ChatML support and the **generative approach** for structured JSON output.

#### LoRA Architecture

```
Qwen2.5 (frozen base weights)
  |
  +-- Attention Layer 1
  |     q_proj: [original weights] + LoRA_A (d×16) * LoRA_B (16×d)
  |     v_proj: [original weights] + LoRA_A (d×16) * LoRA_B (16×d)
  |     (d=896 for 0.5B, d=3584 for 7B)
  |
  +-- Attention Layer 2 ... N
  |     (same LoRA structure; N=24 for 0.5B, N=28 for 7B)
  |
  +-- LM Head (frozen)
        |
        v
      JSON token generation
```

---

### Dataset

#### Generation

The dataset is **synthetically generated** using a template-based approach:

```bash
python fine_tuning/data/generate_dataset.py
```

- **800 training** + **200 test** samples
- **33 company name-to-ticker** mappings (Apple/AAPL, Google/GOOGL, etc.)
- **9 intent categories** with varying tool combinations
- **24 query templates** per intent (with time range variations)
- **ChatML format** for Qwen compatibility

#### Training Data Format

Each sample is formatted as a ChatML conversation:

```
<|im_start|>system
You are a financial tool router. Given a user query about stocks or investments,
output a JSON object with: intent (string), tools (list of tool names to call),
ticker (stock symbol), time_range (period string).
Available tools: get_price_history, get_fundamentals, get_news,
get_analyst_recommendations, get_income_statement<|im_end|>
<|im_start|>user
Show me Tesla's stock chart for the past 3 months<|im_end|>
<|im_start|>assistant
{"intent": "price_check", "tools": ["get_price_history"], "ticker": "TSLA", "time_range": "3mo"}<|im_end|>
```

#### Label Masking

During training, loss is only computed on the **assistant response tokens**. The system prompt and user query tokens are masked with label `-100`, so the model learns to generate the correct JSON given a query without memorizing the prompts.

---

### Training

```bash
conda activate fintech-copilot

# Train with default 0.5B model + wandb logging
python fine_tuning/train.py

# Train with 7B model
python fine_tuning/train.py --model 7b

# Train without wandb
python fine_tuning/train.py --no-wandb

# Override hyperparameters
python fine_tuning/train.py --model 7b --epochs 3 --lr 1e-4 --batch-size 1
```

#### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `0.5b` | Model size preset: `0.5b` or `7b` |
| `--no-wandb` | false | Disable wandb logging |
| `--wandb-project` | `fintech-copilot` | Wandb project name |
| `--epochs` | 2 | Number of training epochs |
| `--lr` | 2e-4 | Learning rate |
| `--batch-size` | auto | Batch size (auto from preset: 4 for 0.5B, 2 for 7B) |

#### Wandb Integration

Training metrics are automatically logged to [Weights & Biases](https://wandb.ai):

- **Logged during training**: train loss, eval loss per step/epoch
- **Logged config**: model name, LoRA params, learning rate, batch size, device
- **Logged at end**: final train/eval loss, runtime, trainable parameter percentage
- **Run name**: auto-generated as `lora-{model_size}-r{lora_r}` (e.g., `lora-7b-r16`)

First-time setup: run `wandb login` and paste your API key.

#### Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 2 |
| Batch Size | 4 (0.5B) / 2 (7B) |
| Learning Rate | 2e-4 |
| Weight Decay | 0.01 |
| Warmup Steps | 20 |
| Max Sequence Length | 256 |
| Optimizer | AdamW (default) |
| Scheduler | Linear decay |

#### Training Results (0.5B)

| Metric | Value |
|--------|-------|
| **Training Loss** | 0.0705 (final: 0.0144) |
| **Eval Loss** | 0.0212 |
| **Training Time** | 225.5 seconds (on Apple MPS) |
| **Adapter Size** | 4.3 MB (safetensors) |

Loss curve progression:
```
Epoch 1 start:  0.7386  (initial random classification head)
Step 20:        0.1214  (rapid learning of schema)
Step 40:        0.0352  (converging)
Epoch 1 end:    0.0218
Epoch 2 end:    0.0144  (fully converged)
```

---

### Evaluation: Before vs After

```bash
# Auto-detect base model from saved adapter config
python fine_tuning/evaluate.py

# Or explicitly specify model size
python fine_tuning/evaluate.py --model 7b
```

This script runs **both** the zero-shot base model and the fine-tuned model on all 200 test samples, measuring four metrics. The base model name is auto-detected from `adapter_config.json` saved during training.

#### Results (Actual, on 200 test samples — 0.5B)

| Metric | Zero-shot Qwen2.5-0.5B | Fine-tuned (LoRA) | Improvement |
|--------|------------------------|--------------------| ------------|
| **Valid JSON Output** | 100.0% | 100.0% | +0.0% |
| **Tool Selection Accuracy** | 33.5% | **100.0%** | **+66.5%** |
| **Ticker Extraction Accuracy** | 71.0% | **100.0%** | **+29.0%** |
| **Intent Classification Accuracy** | 0.0% | **100.0%** | **+100.0%** |

#### Analysis

- **Valid JSON**: The base Qwen2.5-0.5B can produce valid JSON (100%), but with **wrong content**
- **Tool Selection**: Zero-shot gets only 33.5% of tool lists correct — it invents tools like `"get_stock"`, only selects partial tools for full_research queries, etc.
- **Ticker Extraction**: Zero-shot gets 71% right (it can read obvious tickers from queries), but fails on company names like "Palantir" -> "PALANTIR" instead of "PLTR", or "Costco" -> "CLX"
- **Intent Classification**: Zero-shot gets **0%** — it produces free-form intents like `"complete stock analysis"`, `"show"`, `"investigate"` instead of our defined labels

#### Concrete Examples

**Example 1: Zero-shot fails, Fine-tuned succeeds**

Query: `"Complete Palantir stock analysis"`

| | Zero-shot | Fine-tuned |
|--|-----------|------------|
| Intent | `"complete stock analysis"` | `"full_research"` |
| Tools | `["get_price_history", "get_fundamentals"]` (missing 3 tools) | All 5 tools |
| Ticker | `"PALANTIR"` (invalid) | `"PLTR"` |
| Time range | `"1day"` | `"1mo"` |

**Example 2: Partial match vs full match**

Query: `"How has Costco stock done and what's the valuation?"`

| | Zero-shot | Fine-tuned |
|--|-----------|------------|
| Intent | `"Investigate"` | `"price_and_valuation"` |
| Tools | `["get_price_history", "get_news"]` | `["get_price_history", "get_fundamentals"]` |
| Ticker | `"CLX"` (wrong company!) | `"COST"` |

---

## Part 2: n8n + MCP Workflow (Secondary Objective)

### Python MCP Service

The MCP service is a Flask REST API that provides three functions:

1. **Tool Routing** (`/route`) — Uses the fine-tuned model to classify queries
2. **Research Execution** (`/research`) — Fetches data from Yahoo Finance with budget/caching
3. **Full Pipeline** (`/pipeline`) — Combined routing + research in one call

#### Starting the Service

```bash
conda activate fintech-copilot
python mcp_service/server.py
# Server starts on http://localhost:5001
```

---

### Yahoo Finance MCP Tools

Five tools are available, each wrapping the `yfinance` Python library:

| Tool | Returns | Example Data |
|------|---------|-------------|
| `get_price_history` | Current price, period return, high/low, avg volume | `$177.82, +57.8%, high $212.18` |
| `get_fundamentals` | P/E, EPS, market cap, dividend yield, beta, 52-week range | `P/E 37.44, EPS $4.75, Cap $4.32T` |
| `get_news` | Recent news articles with title, publisher, link, date | `"Nvidia stops H200 chip production" (Yahoo Finance)` |
| `get_analyst_recommendations` | Recommendation, target prices, analyst count | `strong_buy, target $265.18, 57 analysts` |
| `get_income_statement` | Revenue, net income, gross margin | `Rev $215.9B, NI $120.1B, GM 71.1%` |

---

### Caching & Budget Enforcement

#### Caching

- **File-based** JSON cache in `mcp_service/cache/`
- **Cache key**: `{tool_name}_{md5(params)}.json`
- **TTL by tool type**:
  - Price data: 1 hour
  - Fundamentals: 24 hours
  - News: 30 minutes
  - Analyst/Income: 24 hours
- Avoids redundant Yahoo Finance API calls

#### Budget Enforcement

The webhook input specifies a `max_mcp_calls` limit. The system:
1. Executes tools in priority order (price -> fundamentals -> news -> analyst -> income)
2. Stops when budget is exhausted
3. Reports which tools were called and which were skipped
4. Generates a memo with whatever data was collected

Example with budget=2:
```
[OK]     get_price_history    (1/2)
[OK]     get_fundamentals     (2/2)
[BUDGET] Skipping get_news    (budget exhausted)
```

---

### n8n Workflow

#### Importing

1. Start n8n: `npx n8n` (or Docker)
2. Open `http://localhost:5678`
3. Import `n8n/workflow.json`
4. Activate the workflow

#### Workflow Nodes

```
[Webhook]  -->  [Route Query]  -->  [Run Research]  -->  [Has Memo?]
POST /webhook/research   POST /route       POST /research        |
                         (fine-tuned model)  (fetch data)     +------+
                                                              |      |
                                                          [Success] [Error]
                                                          (memo+JSONL) (500)
```

#### Testing

```bash
# Via n8n webhook
curl -X POST http://localhost:5678/webhook/research \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is Apple P/E ratio?",
    "budget": {"max_mcp_calls": 5}
  }'

# Directly via Python service (no n8n needed)
curl -X POST http://localhost:5001/pipeline \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Full analysis of Nvidia",
    "budget": {"max_mcp_calls": 5}
  }'
```

---

## Part 3: Output

### Research Memo Format

Each run generates a Markdown research memo with **citation markers** linking claims to specific MCP tools:

```markdown
# Investment Research Memo: NVDA

## Price Performance [1]
- **Current Price**: $177.82 [1]
- **Period Return**: +57.8% [1]
- **Period High**: $212.18 [1]
- **Period Low**: $86.60 [1]

## Fundamentals [2]
- **P/E Ratio**: 37.44 [2]
- **EPS**: 4.75 [2]
- **Market Cap**: $4321.9B [2]
- **Dividend Yield**: 2.00% [2]
- **Beta**: 2.38 [2]

## Recent Catalysts [3]
- Nvidia stops H200 chip production (Yahoo Finance) [3]
- 5-star analyst revamps Nvidia stock price target (TheStreet) [3]

## Analyst Consensus [4]
- **Recommendation**: strong_buy [4]
- **Mean Target**: $265.18 [4]
- **Analysts**: 57 [4]

## Financial Summary [5]
- **Revenue**: $215.9B [5]
- **Net Income**: $120.1B [5]
- **Gross Margin**: 71.1% [5]

## Citations
[1] get_price_history(ticker="NVDA")
[2] get_fundamentals(ticker="NVDA")
[3] get_news(ticker="NVDA")
[4] get_analyst_recommendations(ticker="NVDA")
[5] get_income_statement(ticker="NVDA")
```

When data is missing (e.g., no EPS available), the memo notes `N/A (data unavailable)` and continues calculating with available data.

---

### JSONL Data Flywheel

Every successful run outputs a JSONL entry in `demo/flywheel.jsonl`:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "How has Tesla stock performed over the last 3 months?"
    },
    {
      "role": "assistant",
      "content": "# Investment Research Memo: TSLA\n\n## Price Performance [1]\n- **Current Price**: $396.73 [1]\n..."
    }
  ]
}
```

This follows the standard conversational fine-tuning format (user/assistant pairs), creating a **self-improving data flywheel**: each copilot run generates high-quality training data for future fine-tuning iterations.

---

## Running the Demos

```bash
conda activate fintech-copilot
python demo/run_demo.py
```

The demo runner executes 5 scenarios end-to-end:

| Demo | Query | Tests | Expected Routing |
|------|-------|-------|-----------------|
| 1 | "How has Tesla stock performed over the last 3 months?" | Tool routing (single tool) | `price_check` -> `get_price_history` only |
| 2 | "What is Apple's P/E ratio and market cap?" | Tool routing (single tool) | `valuation` -> `get_fundamentals` only |
| 3 | "Give me a full research report on Nvidia" | Tool routing (all tools) | `full_research` -> all 5 tools |
| 4 | "What's the latest news on Microsoft?" | Tool routing (single tool) | `news_lookup` -> `get_news` only |
| 5 | "Comprehensive analysis of Amazon stock" | Budget enforcement (limit=2) | Routes all 5 tools, but only 2 execute |

All 5 demos **pass with 100% accuracy** on tool selection and ticker extraction.

---

## API Reference

### `GET /health`

Health check. Returns `{"status": "ok"}`.

### `POST /route`

Uses the fine-tuned model to classify a query.

**Request:**
```json
{"query": "What is Tesla stock price?"}
```

**Response:**
```json
{
  "intent": "price_check",
  "tools": ["get_price_history"],
  "ticker": "TSLA",
  "time_range": "1y"
}
```

### `POST /research`

Executes specific tools and generates a research memo.

**Request:**
```json
{
  "query": "Research AAPL",
  "ticker": "AAPL",
  "tools": ["get_fundamentals", "get_price_history"],
  "time_range": "6mo",
  "budget": {"max_mcp_calls": 5}
}
```

**Response:**
```json
{
  "memo": "# Investment Research Memo: AAPL\n...",
  "ticker": "AAPL",
  "tools_called": ["get_fundamentals", "get_price_history"],
  "budget_used": 2,
  "budget_total": 5,
  "call_log": [...],
  "flywheel_jsonl": "{...}"
}
```

### `POST /pipeline`

End-to-end: route query + fetch data + generate memo.

**Request:**
```json
{
  "query": "Full analysis of Nvidia",
  "budget": {"max_mcp_calls": 5}
}
```

**Response:**
```json
{
  "routing": {"intent": "full_research", "tools": [...], "ticker": "NVDA", "time_range": "1mo"},
  "memo": "# Investment Research Memo: NVDA\n...",
  "ticker": "NVDA",
  "budget_used": 5,
  "budget_total": 5,
  "call_log": [...],
  "flywheel_jsonl": "{...}"
}
```

