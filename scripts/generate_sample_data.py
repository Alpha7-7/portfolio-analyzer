"""Generate the synthetic sample dataset shipped with the app.

Prices are simulated (correlated geometric Brownian motion with a market
factor and sector factors), NOT real market data. They exist so the app
runs offline and the demo is reproducible. Switch the sidebar data source
to "Live prices (yfinance)" to analyze real prices.

Usage:  python scripts/generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START, END = "2024-01-02", "2026-12-11"
OUT = Path(__file__).resolve().parents[1] / "data"

# ticker: (company, sector, start price, annual drift, idiosyncratic vol, market beta)
UNIVERSE = {
    "AAPL": ("Apple", "Technology", 185.0, 0.12, 0.18, 1.10),
    "MSFT": ("Microsoft", "Technology", 370.0, 0.14, 0.16, 1.05),
    "NVDA": ("NVIDIA", "Technology", 48.0, 0.45, 0.38, 1.60),
    "TSM": ("Taiwan Semiconductor", "Technology", 102.0, 0.30, 0.28, 1.30),
    "GOOGL": ("Alphabet", "Communication", 139.0, 0.16, 0.20, 1.05),
    "AMZN": ("Amazon", "Consumer Discretionary", 151.0, 0.15, 0.22, 1.15),
    "JPM": ("JPMorgan Chase", "Financials", 170.0, 0.13, 0.15, 1.00),
    "JNJ": ("Johnson & Johnson", "Healthcare", 157.0, 0.02, 0.12, 0.55),
    "XOM": ("Exxon Mobil", "Energy", 100.0, 0.04, 0.20, 0.70),
    "KO": ("Coca-Cola", "Consumer Staples", 59.0, 0.05, 0.11, 0.50),
}
BENCHMARK = ("SPY", 472.0, 0.11)  # ticker, start price, drift; beta 1, no idio noise

HOLDINGS = [
    # ticker, shares, purchase date
    ("AAPL", 40, "2024-01-02"),
    ("MSFT", 20, "2024-01-02"),
    ("NVDA", 120, "2024-01-02"),
    ("TSM", 50, "2024-03-01"),
    ("GOOGL", 35, "2024-01-02"),
    ("AMZN", 30, "2024-06-03"),
    ("JPM", 25, "2024-01-02"),
    ("JNJ", 30, "2024-09-03"),
    ("XOM", 40, "2025-02-03"),
    ("KO", 60, "2024-01-02"),
]


def main() -> None:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range(START, END)
    n, dt = len(dates), 1 / 252

    market = rng.normal(0, 0.15 * np.sqrt(dt), n)
    sectors = {s for _, s, *_ in UNIVERSE.values()}
    sector_shock = {s: rng.normal(0, 0.08 * np.sqrt(dt), n) for s in sectors}

    rows = []
    for ticker, (_, sector, p0, mu, vol, beta) in UNIVERSE.items():
        idio = rng.normal(0, vol * np.sqrt(dt), n)
        shocks = beta * market + sector_shock[sector] + idio
        total_var = (beta * 0.15) ** 2 + 0.08**2 + vol**2
        log_ret = (mu - 0.5 * total_var) * dt + shocks
        log_ret[0] = 0.0
        prices = p0 * np.exp(np.cumsum(log_ret))
        rows.append(pd.DataFrame({"Date": dates, "Ticker": ticker, "Close": prices.round(2)}))

    b_ticker, b_p0, b_mu = BENCHMARK
    b_ret = (b_mu - 0.5 * 0.15**2) * dt + market
    b_ret[0] = 0.0
    rows.append(
        pd.DataFrame({"Date": dates, "Ticker": b_ticker, "Close": (b_p0 * np.exp(np.cumsum(b_ret))).round(2)})
    )

    prices = pd.concat(rows, ignore_index=True)
    prices["Date"] = prices["Date"].dt.strftime("%Y-%m-%d")

    lookup = prices.set_index(["Date", "Ticker"])["Close"]
    holdings = []
    for ticker, shares, buy_date in HOLDINGS:
        company, sector, *_ = UNIVERSE[ticker]
        holdings.append(
            {
                "Ticker": ticker,
                "Company": company,
                "Sector": sector,
                "Shares": shares,
                "AvgCost": float(lookup[(buy_date, ticker)]),
                "PurchaseDate": buy_date,
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    prices.to_csv(OUT / "sample_prices.csv", index=False)
    pd.DataFrame(holdings).to_csv(OUT / "sample_holdings.csv", index=False)
    print(f"Wrote {len(prices):,} price rows and {len(holdings)} holdings to {OUT}")


if __name__ == "__main__":
    main()
