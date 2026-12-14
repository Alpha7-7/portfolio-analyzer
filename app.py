"""Stock Analyst Agent: upload a transaction CSV, see holdings, performance and an AI analyst.

Run with:  uv run streamlit run app.py
"""

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from components import ai_chat_tab, data_upload_tab, historical_performance_tab, portfolio_view_tab
from utils import portfolio_math as pm
from utils.data_processing import upload_stats

load_dotenv()

st.set_page_config(page_title="Stock Analyst Agent", page_icon="📈", layout="wide")

for key, default in {"transactions": None, "upload_warnings": [], "chat_history": [], "summary": None}.items():
    st.session_state.setdefault(key, default)

st.title("📈 Stock Analyst Agent")
st.caption("Upload your US stock transaction history to see holdings, performance and an AI analyst. Not financial advice.")


def analyze(tx: pd.DataFrame) -> dict:
    """Run FIFO, fetch prices and compute performance once per rerun; shared by tabs 2-4."""
    holdings, realized = pm.fifo_holdings(tx)
    tickers = tuple(sorted(holdings["ticker"])) if len(holdings) else tuple()
    prices = pm.fetch_prices(tickers) if tickers else pd.DataFrame(columns=["ticker", "price", "prev_close", "day_change_pct", "as_of", "source"])
    priced = pm.holdings_with_prices(holdings, prices)
    perf = pm.performance(tx, priced, realized)
    missing = sorted(set(tickers) - set(prices["ticker"]))
    return {"tx": tx, "holdings": priced, "realized": realized, "prices": prices, "perf": perf,
            "missing_prices": missing, "stats": upload_stats(tx)}


tabs = st.tabs(["📤 Data Upload", "📊 Consolidated Portfolio View", "📈 Historical Performance", "🤖 AI Analyst Chat"])

with tabs[0]:
    data_upload_tab.render()

tx = st.session_state["transactions"]
analysis, error = None, None
if tx is not None:
    try:
        analysis = analyze(tx)
    except pm.PortfolioError as e:
        error = str(e)
    except Exception as e:  # price fetch or other runtime failure
        error = f"Could not analyze the portfolio: {e}"

if analysis and os.environ.get("PRICE_SNAPSHOT_CSV"):
    st.sidebar.warning("Using an offline price snapshot (PRICE_SNAPSHOT_CSV), not live yfinance prices.")

for tab, module in zip(tabs[1:], [portfolio_view_tab, historical_performance_tab, ai_chat_tab]):
    with tab:
        if tx is None:
            st.info("Upload a transaction CSV in the **Data Upload** tab to get started.")
        elif error:
            st.error(f"**Can't calculate holdings.** {error}")
        else:
            module.render(analysis)
