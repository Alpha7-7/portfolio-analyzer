import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics as A  # noqa: E402


def _prices(rows):
    return A.normalize_prices(pd.DataFrame(rows, columns=["Date", "Ticker", "Close"]))


def test_wide_format_prices_are_accepted():
    raw = pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "aapl": [100, 101], "msft": [200, 198]})
    p = A.normalize_prices(raw)
    assert set(p["Ticker"]) == {"AAPL", "MSFT"}
    assert len(p) == 4


def test_missing_holdings_column_is_a_clear_error():
    p = _prices([("2025-01-02", "AAPL", 100)])
    with pytest.raises(A.DataError, match="AvgCost"):
        A.normalize_holdings(pd.DataFrame({"Ticker": ["AAPL"], "Shares": [1]}), p)


def test_unknown_ticker_is_a_clear_error():
    p = _prices([("2025-01-02", "AAPL", 100)])
    h = pd.DataFrame({"Ticker": ["ZZZZ"], "Shares": [1], "AvgCost": [1]})
    with pytest.raises(A.DataError, match="ZZZZ"):
        A.normalize_holdings(h, p)


def test_duplicate_lots_are_merged_with_weighted_cost():
    p = _prices([("2025-01-02", "AAPL", 100)])
    h = pd.DataFrame({"Ticker": ["AAPL", "aapl"], "Shares": [10, 30], "AvgCost": [100, 200]})
    out = A.normalize_holdings(h, p)
    assert len(out) == 1
    assert out.loc[0, "Shares"] == 40
    assert out.loc[0, "AvgCost"] == pytest.approx(175)


def test_new_purchase_is_not_counted_as_a_gain():
    # A flat at 100; B bought on day 3. Prices never move, so every return is 0.
    p = _prices(
        [(d, t, px) for d in ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"] for t, px in [("A", 100), ("B", 50)]]
    )
    h = A.normalize_holdings(
        pd.DataFrame(
            {"Ticker": ["A", "B"], "Shares": [10, 10], "AvgCost": [100, 50], "PurchaseDate": ["2025-01-02", "2025-01-06"]}
        ),
        p,
    )
    port = A.portfolio_series(A.to_wide(p), h)
    assert port["Value"].iloc[-1] == 1500
    assert np.allclose(port["Return"].dropna(), 0.0)


def test_returns_match_hand_calculation():
    p = _prices([("2025-01-02", "A", 100), ("2025-01-03", "A", 110), ("2025-01-06", "A", 99)])
    h = A.normalize_holdings(pd.DataFrame({"Ticker": ["A"], "Shares": [2], "AvgCost": [100]}), p)
    port = A.portfolio_series(A.to_wide(p), h)
    assert port["Return"].iloc[1] == pytest.approx(0.10)
    assert port["Return"].iloc[2] == pytest.approx(-0.10)
    mdd, _ = A.max_drawdown(port["Return"].iloc[1:])
    assert mdd == pytest.approx(-0.10)


def test_summary_on_sample_data_is_consistent():
    root = Path(__file__).resolve().parents[1] / "data"
    p = A.normalize_prices(pd.read_csv(root / "sample_prices.csv"))
    h = A.normalize_holdings(pd.read_csv(root / "sample_holdings.csv"), p)
    wide = A.to_wide(p)
    port = A.portfolio_series(wide, h)
    table = A.holdings_table(wide, h)
    bench = wide["SPY"].pct_change()
    s = A.summarize(port, table, bench, risk_free=0.04)

    assert s.value == pytest.approx(table["MarketValue"].sum())
    assert table["Weight"].sum() == pytest.approx(1.0)
    assert -1 < s.max_dd <= 0
    assert 0 < s.ann_vol < 1
    assert not math.isnan(s.beta)
    # Sample purchases happen at that day's close, so over the full history the
    # P&L contributions add up to market value minus cost basis.
    assert A.contribution(wide, h).sum() == pytest.approx(s.unrealized_pl, rel=1e-9)


def test_monthly_table_shape():
    idx = pd.bdate_range("2025-01-01", "2025-03-31")
    r = pd.Series(0.001, index=idx)
    t = A.monthly_returns(r)
    assert list(t.columns) == [1, 2, 3]
    assert t.loc[2025, 1] == pytest.approx(1.001 ** len(idx[idx.month == 1]) - 1)


def test_yfinance_multiindex_frame_is_converted():
    idx = pd.DatetimeIndex(["2025-01-02", "2025-01-03"], name="Date")
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["AAPL", "SPY"]], names=["Price", "Ticker"])
    df = pd.DataFrame(np.arange(8).reshape(2, 4) + 1.0, index=idx, columns=cols)
    out = A.yfinance_to_long(df)
    assert set(out["Ticker"]) == {"AAPL", "SPY"}
    assert len(out) == 4


def test_insight_dollars_are_escaped_for_markdown():
    import insights as I

    assert I.md_safe("cost $1,785 and $20") == "cost \\$1,785 and \\$20"
    assert I.md_safe("already \\$5") == "already \\$5"


def test_claude_path_with_mocked_client(monkeypatch):
    import types

    import anthropic

    import insights as I

    sent = {}

    class FakeMessages:
        def create(self, **kw):
            sent.update(kw)
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="- Up $5 overall")])

    class FakeClient:
        def __init__(self, api_key):
            self.messages = FakeMessages()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    assert I.claude_available()
    out = I.claude_insights({"period_return_twr": 0.1})
    assert out == "- Up \\$5 overall"
    assert sent["model"] == I.MODEL and "period_return_twr" in sent["messages"][0]["content"]
