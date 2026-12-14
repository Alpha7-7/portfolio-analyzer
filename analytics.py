"""Portfolio analytics: data loading, validation and metrics.

Everything here is plain pandas, with no Streamlit, so it can be unit-tested
and reused outside the app.

Conventions
-----------
prices    long format DataFrame [Date, Ticker, Close]; Date is datetime64
wide      Date-indexed DataFrame with one Close column per ticker
holdings  DataFrame [Ticker, Shares, AvgCost, PurchaseDate, Company?, Sector?]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
REQUIRED_HOLDING_COLS = {"Ticker", "Shares", "AvgCost"}


class DataError(ValueError):
    """Raised when an input CSV can't be interpreted. Message is user-facing."""


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #
def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def normalize_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Accept long [Date, Ticker, Close] or wide [Date, AAPL, MSFT, ...] prices."""
    df = _clean_columns(raw)
    lower = {c.lower(): c for c in df.columns}
    if "date" not in lower:
        raise DataError("Prices CSV needs a 'Date' column.")
    df = df.rename(columns={lower["date"]: "Date"})

    if {"ticker", "close"} <= lower.keys():
        df = df.rename(columns={lower["ticker"]: "Ticker", lower["close"]: "Close"})
        df = df[["Date", "Ticker", "Close"]]
    else:  # wide format: every non-Date column is a ticker
        value_cols = [c for c in df.columns if c != "Date"]
        if not value_cols:
            raise DataError("Prices CSV needs either Ticker + Close columns or one column per ticker.")
        df = df.melt(id_vars="Date", value_vars=value_cols, var_name="Ticker", value_name="Close")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"])
    df = df[df["Close"] > 0]
    if df.empty:
        raise DataError("Prices CSV has no usable rows after parsing dates and prices.")
    return (
        df.drop_duplicates(["Date", "Ticker"], keep="last")
        .sort_values(["Ticker", "Date"])
        .reset_index(drop=True)
    )


def normalize_holdings(raw: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Validate holdings and fill optional columns with sensible defaults."""
    df = _clean_columns(raw)
    missing = REQUIRED_HOLDING_COLS - set(df.columns)
    if missing:
        raise DataError(f"Holdings CSV is missing column(s): {', '.join(sorted(missing))}.")

    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["Shares"] = pd.to_numeric(df["Shares"], errors="coerce")
    df["AvgCost"] = pd.to_numeric(df["AvgCost"], errors="coerce")
    df = df.dropna(subset=["Shares", "AvgCost"])
    df = df[df["Shares"] > 0]

    first_date = prices["Date"].min()
    if "PurchaseDate" in df.columns:
        df["PurchaseDate"] = pd.to_datetime(df["PurchaseDate"], errors="coerce").fillna(first_date)
    else:
        df["PurchaseDate"] = first_date
    df["Company"] = df["Company"] if "Company" in df.columns else df["Ticker"]
    df["Sector"] = df["Sector"].fillna("Unclassified") if "Sector" in df.columns else "Unclassified"

    # one row per ticker: sum shares, share-weighted average cost, earliest purchase
    df["_cost"] = df["Shares"] * df["AvgCost"]
    df = (
        df.groupby("Ticker", as_index=False)
        .agg(
            Company=("Company", "first"),
            Sector=("Sector", "first"),
            Shares=("Shares", "sum"),
            _cost=("_cost", "sum"),
            PurchaseDate=("PurchaseDate", "min"),
        )
        .assign(AvgCost=lambda d: d["_cost"] / d["Shares"])
        .drop(columns="_cost")
    )

    known = set(prices["Ticker"])
    unknown = sorted(set(df["Ticker"]) - known)
    if unknown:
        raise DataError(f"No prices found for: {', '.join(unknown)}. Add them to the prices CSV.")
    if df.empty:
        raise DataError("Holdings CSV has no rows with positive shares.")
    return df[["Ticker", "Company", "Sector", "Shares", "AvgCost", "PurchaseDate"]].reset_index(drop=True)


def to_wide(prices: pd.DataFrame) -> pd.DataFrame:
    """Pivot to Date x Ticker and forward-fill gaps (holidays, missing days)."""
    return prices.pivot(index="Date", columns="Ticker", values="Close").sort_index().ffill()


def yfinance_to_long(downloaded: pd.DataFrame) -> pd.DataFrame:
    """Convert a yfinance.download() frame (single or MultiIndex columns) to long prices."""
    if isinstance(downloaded.columns, pd.MultiIndex):
        close = downloaded["Close"]
    else:
        close = downloaded[["Close"]]
    close = close.reset_index().rename(columns={close.index.name or "index": "Date"})
    return normalize_prices(close)


# --------------------------------------------------------------------------- #
# Portfolio construction
# --------------------------------------------------------------------------- #
def positions_value(wide: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    """Daily market value per holding; zero before each purchase date."""
    cols = holdings["Ticker"].tolist()
    shares = holdings.set_index("Ticker")["Shares"]
    held = pd.DataFrame(
        {t: wide.index >= d for t, d in zip(holdings["Ticker"], holdings["PurchaseDate"])},
        index=wide.index,
    )
    return wide[cols].mul(shares, axis=1).where(held, 0.0).fillna(0.0)


def portfolio_series(wide: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    """Portfolio value, external cash flows, and time-weighted daily returns.

    A purchase is treated as a cash inflow on its purchase date, so buying a
    new position doesn't show up as a "gain". Daily TWR:
        r_t = (V_t - F_t) / V_{t-1} - 1
    """
    pv = positions_value(wide, holdings)
    value = pv.sum(axis=1)

    flows = pd.Series(0.0, index=wide.index)
    for _, h in holdings.iterrows():
        on_or_after = wide.index[wide.index >= h["PurchaseDate"]]
        if len(on_or_after):
            d = on_or_after[0]
            flows.loc[d] += h["Shares"] * wide.at[d, h["Ticker"]]

    prev = value.shift(1)
    ret = ((value - flows) / prev - 1).where(prev > 0)
    out = pd.DataFrame({"Value": value, "Flow": flows, "Return": ret})
    return out[out["Value"] > 0]


def growth_index(returns: pd.Series, base: float = 100.0) -> pd.Series:
    """Compound daily returns into an index starting at `base`."""
    r = returns.fillna(0.0)
    return base * (1 + r).cumprod()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def max_drawdown(returns: pd.Series) -> tuple[float, pd.Series]:
    """Return (max drawdown as a negative fraction, drawdown series)."""
    idx = growth_index(returns, 1.0)
    dd = idx / idx.cummax() - 1
    return float(dd.min()) if len(dd) else 0.0, dd


def annualized_return(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    total = float((1 + r).prod())
    return total ** (TRADING_DAYS / len(r)) - 1


def annualized_vol(returns: pd.Series) -> float:
    r = returns.dropna()
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else float("nan")


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    vol = annualized_vol(returns)
    if not vol or np.isnan(vol):
        return float("nan")
    return (annualized_return(returns) - risk_free) / vol


def beta(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    pair = pd.concat([returns, benchmark_returns], axis=1).dropna()
    if len(pair) < 2:
        return float("nan")
    var = pair.iloc[:, 1].var()
    return float(pair.cov().iloc[0, 1] / var) if var else float("nan")


@dataclass
class Summary:
    start: pd.Timestamp
    end: pd.Timestamp
    value: float
    cost_basis: float
    unrealized_pl: float
    unrealized_pct: float
    day_change: float
    day_change_pct: float
    period_return: float
    ann_return: float
    ann_vol: float
    sharpe: float
    max_dd: float
    beta: float
    benchmark_return: float


def summarize(
    port: pd.DataFrame,
    holdings_table: pd.DataFrame,
    benchmark_returns: pd.Series | None,
    risk_free: float,
) -> Summary:
    r = port["Return"].iloc[1:]  # first day of the window has no prior value
    value = float(port["Value"].iloc[-1])
    cost = float(holdings_table["CostBasis"].sum())
    prev_value = float(port["Value"].iloc[-2]) if len(port) > 1 else value
    last_flow = float(port["Flow"].iloc[-1]) if len(port) > 1 else 0.0
    day_change = value - prev_value - last_flow

    if benchmark_returns is not None:
        b = benchmark_returns.reindex(r.index)
        bench_ret = float((1 + b.fillna(0)).prod() - 1)
        port_beta = beta(r, b)
    else:
        bench_ret, port_beta = float("nan"), float("nan")

    return Summary(
        start=port.index[0],
        end=port.index[-1],
        value=value,
        cost_basis=cost,
        unrealized_pl=value - cost,
        unrealized_pct=(value - cost) / cost if cost else float("nan"),
        day_change=day_change,
        day_change_pct=day_change / prev_value if prev_value else float("nan"),
        period_return=float((1 + r.fillna(0)).prod() - 1),
        ann_return=annualized_return(r),
        ann_vol=annualized_vol(r),
        sharpe=sharpe_ratio(r, risk_free),
        max_dd=max_drawdown(r)[0],
        beta=port_beta,
        benchmark_return=bench_ret,
    )


def holdings_table(wide: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    """Per-position snapshot at the last date in `wide`."""
    last = wide.iloc[-1]
    prev = wide.iloc[-2] if len(wide) > 1 else last
    t = holdings.copy()
    t["Price"] = t["Ticker"].map(last)
    t["DayChangePct"] = t["Ticker"].map(last / prev - 1)
    t["MarketValue"] = t["Shares"] * t["Price"]
    t["CostBasis"] = t["Shares"] * t["AvgCost"]
    t["UnrealizedPL"] = t["MarketValue"] - t["CostBasis"]
    t["UnrealizedPct"] = t["UnrealizedPL"] / t["CostBasis"]
    total = t["MarketValue"].sum()
    t["Weight"] = t["MarketValue"] / total if total else 0.0
    return t.sort_values("MarketValue", ascending=False).reset_index(drop=True)


def contribution(wide: pd.DataFrame, holdings: pd.DataFrame) -> pd.Series:
    """Dollar P&L contributed by each holding over the window (price change x shares)."""
    pv = positions_value(wide, holdings)
    flows = pd.DataFrame(0.0, index=pv.index, columns=pv.columns)
    for _, h in holdings.iterrows():
        on_or_after = pv.index[pv.index >= h["PurchaseDate"]]
        if len(on_or_after) and on_or_after[0] > pv.index[0]:
            flows.at[on_or_after[0], h["Ticker"]] = pv.at[on_or_after[0], h["Ticker"]]
    pnl = pv.iloc[-1] - pv.iloc[0] - flows.sum()
    return pnl.sort_values()


def asset_returns(wide: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    return wide[tickers].pct_change().iloc[1:]


def rolling_vol(returns: pd.Series, window: int = 21) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def monthly_returns(returns: pd.Series) -> pd.DataFrame:
    """Year x Month table of compounded monthly returns."""
    r = returns.dropna()
    if r.empty:
        return pd.DataFrame()
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    table = m.unstack()
    table.index.name, table.columns.name = "Year", "Month"
    return table
