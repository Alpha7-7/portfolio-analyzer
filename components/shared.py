"""Formatting helpers and the LLM context shared by the tabs."""

import math

import pandas as pd

from utils import llm_agent as llm

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def color_for(ticker: str) -> str:
    """Stable colour per ticker (alphabetical order), so colours follow the stock, not its rank."""
    names = getattr(color_for, "tickers", [ticker])
    i = names.index(ticker) if ticker in names else len(names)
    return SERIES[i] if i < len(SERIES) else "#9c9c9c"


def fmt_usd(x: float) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


def fmt_pct(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.2%}"


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def context_for(a: dict) -> str:
    """Compact JSON context for Groq: only numbers the app computed."""
    h, p = a["holdings"], a["perf"]
    holdings = [
        {"ticker": r.ticker, "quantity": _r(r.quantity, 4), "avg_cost_fifo": _r(r.avg_cost), "current_price": _r(r.price),
         "market_value": _r(r.market_value), "unrealized_gain": _r(r.unrealized_gain), "unrealized_pct": _r(r.unrealized_pct, 4),
         "allocation_pct": _r(r.allocation, 4), "previous_close": _r(r.prev_close),
         "day_change_pct": _r(r.day_change_pct, 4), "day_change_value": _r(r.day_change_value)}
        for r in h.itertuples()
    ]
    perf = {"total_investment": _r(p.total_investment), "total_sells": _r(p.total_sells), "current_value": _r(p.current_value),
            "total_return": _r(p.total_return), "total_return_pct": _r(p.total_return_pct, 4), "realized_gain": _r(p.realized_gain),
            "unrealized_gain": _r(p.unrealized_gain), "xirr": _r(p.xirr, 4), "valuation_date": str(p.valuation_date),
            "day_change_value_total": _r(h["day_change_value"].sum(skipna=True)),
            "prices_missing_for": a["missing_prices"],
            "price_source": a["prices"]["source"].iloc[0] if len(a["prices"]) else None,
            "prices_as_of": a["prices"]["as_of"].max() if len(a["prices"]) else None}
    realized = [{k: (_r(v) if isinstance(v, float) else v) for k, v in row.items()} for row in a["realized"].to_dict("records")]
    tx = a["tx"].assign(date=a["tx"]["date"].dt.strftime("%Y-%m-%d"))[["date", "ticker", "transaction_type", "quantity", "price"]]
    stats = {k: (v.strftime("%Y-%m-%d") if isinstance(v, pd.Timestamp) else v) for k, v in a["stats"].items()}
    return llm.build_context(stats, holdings, perf, realized, tx.to_dict("records"))
