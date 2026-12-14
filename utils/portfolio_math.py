"""Portfolio calculations: FIFO holdings, returns, XIRR and market prices."""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

try:
    import streamlit as st

    _cache = st.cache_data(ttl=600, show_spinner=False)
except Exception:  # pragma: no cover - streamlit always present in the app
    def _cache(fn):
        return fn


class PortfolioError(ValueError):
    """Raised when the transaction history is inconsistent (e.g. selling more than you own)."""


# --------------------------------------------------------------------------- FIFO
def fifo_holdings(tx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay transactions with FIFO lots.

    Returns:
      holdings: ticker, quantity, cost_basis, avg_cost   (open positions only)
      realized: ticker, shares_sold, proceeds, cost_of_sold, realized_gain
    Raises PortfolioError on a sell larger than the shares held at that point.
    """
    lots: dict[str, deque] = {}
    realized: dict[str, dict] = {}
    eps = 1e-9
    for row in tx.itertuples(index=False):
        q = lots.setdefault(row.ticker, deque())
        if row.transaction_type == "Buy":
            q.append([row.quantity, row.price])
            continue
        held = sum(lot[0] for lot in q)
        if row.quantity > held + eps:
            when = row.date.strftime("%Y-%m-%d")
            if held <= eps:
                raise PortfolioError(f"{row.ticker}: sell of {row.quantity:g} shares on {when} happens before any shares are held.")
            raise PortfolioError(
                f"{row.ticker}: sell of {row.quantity:g} shares on {when} exceeds the {held:g} shares held at that date."
            )
        remaining, cost = row.quantity, 0.0
        while remaining > eps:
            lot = q[0]
            take = min(lot[0], remaining)
            cost += take * lot[1]
            lot[0] -= take
            remaining -= take
            if lot[0] <= eps:
                q.popleft()
        r = realized.setdefault(row.ticker, {"shares_sold": 0.0, "proceeds": 0.0, "cost_of_sold": 0.0})
        r["shares_sold"] += row.quantity
        r["proceeds"] += row.quantity * row.price
        r["cost_of_sold"] += cost

    hold_rows = []
    for t, q in lots.items():
        qty = sum(lot[0] for lot in q)
        if qty > eps:
            cb = sum(lot[0] * lot[1] for lot in q)
            hold_rows.append({"ticker": t, "quantity": qty, "cost_basis": cb, "avg_cost": cb / qty})
    holdings = pd.DataFrame(hold_rows, columns=["ticker", "quantity", "cost_basis", "avg_cost"])

    realized_df = pd.DataFrame(
        [{"ticker": t, **v, "realized_gain": v["proceeds"] - v["cost_of_sold"]} for t, v in realized.items()],
        columns=["ticker", "shares_sold", "proceeds", "cost_of_sold", "realized_gain"],
    )
    return holdings.sort_values("ticker").reset_index(drop=True), realized_df


# --------------------------------------------------------------------------- prices
@_cache
def fetch_prices(tickers: tuple[str, ...]) -> pd.DataFrame:
    """Latest close and previous close per ticker.

    Uses yfinance by default. Set PRICE_SNAPSHOT_CSV to a CSV with columns
    ticker,price,prev_close,as_of to run offline (the app labels this clearly).
    Returns columns: ticker, price, prev_close, day_change_pct, as_of, source. Tickers with no data are omitted.
    """
    snap = os.environ.get("PRICE_SNAPSHOT_CSV")
    if snap:
        df = pd.read_csv(snap)
        df["ticker"] = df["ticker"].str.upper()
        df = df[df["ticker"].isin(tickers)].copy()
        df["day_change_pct"] = df["price"] / df["prev_close"] - 1
        df["source"] = "offline snapshot"
        return df[["ticker", "price", "prev_close", "day_change_pct", "as_of", "source"]].reset_index(drop=True)

    import yfinance as yf

    raw = yf.download(list(tickers), period="7d", interval="1d", auto_adjust=False, progress=False, threads=True)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["ticker", "price", "prev_close", "day_change_pct", "as_of", "source"])
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
    rows = []
    for t in tickers:
        if t not in close.columns:
            continue
        s = close[t].dropna()
        if s.empty:
            continue
        prev = float(s.iloc[-2]) if len(s) > 1 else float("nan")
        rows.append({"ticker": t, "price": float(s.iloc[-1]), "prev_close": prev,
                     "day_change_pct": float(s.iloc[-1]) / prev - 1 if prev == prev else float("nan"),
                     "as_of": s.index[-1].strftime("%Y-%m-%d"), "source": "yfinance"})
    return pd.DataFrame(rows, columns=["ticker", "price", "prev_close", "day_change_pct", "as_of", "source"])


# --------------------------------------------------------------------------- holdings + metrics
def holdings_with_prices(holdings: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Join prices onto FIFO holdings and compute value, unrealized gain, allocation and today's move.

    Holdings without a price keep NaN values and are excluded from totals and allocation.
    """
    h = holdings.merge(prices[["ticker", "price", "prev_close", "day_change_pct"]], on="ticker", how="left")
    h["market_value"] = h["quantity"] * h["price"]
    h["unrealized_gain"] = h["market_value"] - h["cost_basis"]
    h["unrealized_pct"] = h["unrealized_gain"] / h["cost_basis"]
    h["day_change_value"] = h["quantity"] * (h["price"] - h["prev_close"])
    total = h["market_value"].sum(skipna=True)
    h["allocation"] = h["market_value"] / total if total else np.nan
    return h.sort_values("market_value", ascending=False, na_position="last").reset_index(drop=True)


def xirr(cashflows: list[tuple[date, float]]) -> float | None:
    """Annualized internal rate of return for irregular cashflows (Actual/365).

    Returns None if it can't be computed (fewer than 2 flows, no sign change, or no root found).
    """
    flows = [(pd.Timestamp(d), float(a)) for d, a in cashflows if a and not np.isnan(a)]
    if len(flows) < 2:
        return None
    amounts = np.array([a for _, a in flows])
    if not (amounts.min() < 0 < amounts.max()):
        return None
    t0 = min(d for d, _ in flows)
    years = np.array([(d - t0).days / 365.0 for d, _ in flows])
    if years.max() <= 0:
        return None

    def npv(r):
        return float(np.sum(amounts / (1.0 + r) ** years))

    from scipy.optimize import brentq

    lo, hi = -0.9999, 10.0
    f_lo, f_hi = npv(lo), npv(hi)
    # widen the upper bound for very high returns
    while f_lo * f_hi > 0 and hi < 1e4:
        hi *= 10
        f_hi = npv(hi)
    if f_lo * f_hi > 0:
        return None
    try:
        return float(brentq(npv, lo, hi, maxiter=500))
    except (ValueError, RuntimeError):
        return None


@dataclass
class Performance:
    total_investment: float
    total_sells: float
    current_value: float
    total_return: float
    total_return_pct: float
    realized_gain: float
    unrealized_gain: float
    xirr: float | None
    valuation_date: date
    priced_complete: bool


def performance(tx: pd.DataFrame, holdings_priced: pd.DataFrame, realized: pd.DataFrame, today: date | None = None) -> Performance:
    today = today or date.today()
    buys = tx[tx["transaction_type"] == "Buy"]
    sells = tx[tx["transaction_type"] == "Sell"]
    total_inv = float(buys["amount"].sum())
    total_sells = float(sells["amount"].sum())
    value = float(holdings_priced["market_value"].sum(skipna=True))
    total_ret = total_sells + value - total_inv
    complete = bool(holdings_priced["price"].notna().all())
    flows = [(d, -a) for d, a in zip(buys["date"], buys["amount"])] + [(d, a) for d, a in zip(sells["date"], sells["amount"])]
    if value > 0:
        flows.append((pd.Timestamp(today), value))
    return Performance(
        total_investment=total_inv,
        total_sells=total_sells,
        current_value=value,
        total_return=total_ret,
        total_return_pct=total_ret / total_inv if total_inv else float("nan"),
        realized_gain=float(realized["realized_gain"].sum()) if len(realized) else 0.0,
        unrealized_gain=float(holdings_priced["unrealized_gain"].sum(skipna=True)),
        xirr=xirr(flows) if complete else None,
        valuation_date=today,
        priced_complete=complete,
    )


def cumulative_cashflows(tx: pd.DataFrame) -> pd.DataFrame:
    """Running totals of money invested, proceeds received, and net cash in, by transaction date."""
    d = tx.copy()
    d["invested"] = np.where(d["transaction_type"] == "Buy", d["amount"], 0.0)
    d["proceeds"] = np.where(d["transaction_type"] == "Sell", d["amount"], 0.0)
    g = d.groupby("date")[["invested", "proceeds"]].sum().cumsum()
    g["net_invested"] = g["invested"] - g["proceeds"]
    return g.reset_index()
