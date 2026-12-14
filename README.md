# Stock Analyst Agent

An AI-powered Streamlit app that turns a US stock **transaction history CSV** into a portfolio dashboard with an AI analyst. Upload your buys and sells; the app works out what you still own with FIFO cost basis, fetches prices with yfinance, computes total return and XIRR, and uses Groq for a portfolio summary and a chat analyst grounded in your data.

Built for **Week 1 (Data to Dashboard, Path A)** of The Gen Academy's *Mastering Agentic AI*, following the solution kit's Refined Prompt.

## Features

| Tab | What it shows |
|---|---|
| **Data Upload** | CSV upload (no manual entry), validation with row-level error messages, cleaned data preview, and stats: transactions, unique tickers, date range, buy and sell counts |
| **Consolidated Portfolio View** | Allocation pie chart, Total Current Portfolio Value, holdings table (quantity, FIFO average cost, current price, market value, unrealized gain $ and %), and a 2–3 sentence Groq health summary that flags concentration risk |
| **Historical Performance** | Total Investment, Total Sells, Current Portfolio Value, Total Return (with %), XIRR, realized vs unrealized gain, a cumulative cashflow chart, realized results by ticker, and the transaction table |
| **AI Analyst Chat** | Groq-powered chat with history. Context includes transactions, holdings, allocation, gains and metrics, plus each holding's move since the previous close, so "Why is my portfolio down today?" is answered from data, not invented news |

## Folder structure

```
stock-analyst-agent/
├── app.py                          # entry point: page config, session state, 4 tabs
├── pyproject.toml / uv.lock        # uv-managed dependencies
├── .env.example
├── utils/
│   ├── data_processing.py          # CSV validation, cleaning, normalization, sorting
│   ├── portfolio_math.py           # FIFO, prices (yfinance), metrics, XIRR
│   └── llm_agent.py                # Groq client, prompts, summary + chat, error handling
├── components/
│   ├── data_upload_tab.py
│   ├── portfolio_view_tab.py
│   ├── historical_performance_tab.py
│   ├── ai_chat_tab.py
│   └── shared.py                   # formatting + LLM context builder
├── data/sample_transactions.csv    # the solution kit's sample data
└── tests/                          # 20 tests: FIFO, XIRR, validation, Groq wrapper, headless app runs
```

## CSV format

```
ticker,date,transaction_type,quantity,price
AAPL,2023-01-10,Buy,10,145.00
MSFT,2023-02-15,Buy,5,250.00
AAPL,2023-06-20,Sell,3,180.00
NVDA,2023-09-01,Buy,4,470.00
```

`transaction_type` is Buy or Sell (any case). Tickers are uppercased. Quantity and price must be positive. `data/sample_transactions.csv` holds the kit's 13-transaction sample (AAPL, MSFT, TSLA).

## Setup (uv only)

```bash
# install uv if needed: https://docs.astral.sh/uv/
uv sync                       # creates .venv from pyproject.toml + uv.lock
cp .env.example .env          # then add your Groq key
```

To recreate from scratch: `uv init` then `uv add streamlit pandas numpy yfinance plotly groq python-dotenv scipy`.

## Environment variables

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Required for the AI summary and chat. Without it the app still runs and shows a warning in place of AI output. |
| `GROQ_MODEL` | Optional, default `llama-3.1-8b-instant` |
| `PRICE_SNAPSHOT_CSV` | Optional, offline/testing only: a CSV of `ticker,price,prev_close,as_of` used instead of yfinance. The app shows a warning while it's set. |

## Run

```bash
uv run streamlit run app.py
```

Upload `data/sample_transactions.csv`, check the holdings and performance tabs, then ask the AI Analyst: "Summarize my historical trading performance."

Tests: `uv run --group dev pytest -q`

## Notes on FIFO cost basis

Each buy adds a lot. Each sell consumes the oldest lots first. Remaining lots give current quantity and cost basis; average cost = remaining cost basis ÷ quantity. Fully sold positions drop out of holdings. A sell larger than the shares held at that date (including a sell before any buy) stops the analysis with an error naming the ticker, date and quantities. On the same day, buys are processed before sells. Exact duplicate rows are kept with a warning, since identical trades can happen.

On the kit sample, for example, AAPL ends with 10 shares: 5 @ $169.23 and 5 @ $190.27, an average cost of $179.75.

## Notes on XIRR

XIRR is the annualized return that sets the net present value of all cashflows to zero, using actual dates (Actual/365):

- each Buy is a negative cashflow on its date
- each Sell is a positive cashflow on its date
- today's portfolio value is a final positive cashflow

It's solved with `scipy.optimize.brentq`. If it can't be computed (no sign change, a zero time span, or holdings with no price), the app says why instead of showing a number.

Total Return = Total Sells + Current Portfolio Value − Total Investment, which equals realized plus unrealized gain under FIFO (a test checks this).

## Disclaimer

For educational and informational use only. Not financial advice. The AI analyst only uses your uploaded transactions, yfinance prices and computed metrics. It doesn't have news data and is told not to invent reasons for price moves.
