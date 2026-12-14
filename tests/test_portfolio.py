import io
import sys
import types
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import llm_agent as llm  # noqa: E402
from utils import portfolio_math as pm  # noqa: E402
from utils.data_processing import ValidationError, read_csv, validate_transactions  # noqa: E402

SAMPLE = ROOT / "data" / "sample_transactions.csv"
PRICES = pd.DataFrame({"ticker": ["AAPL", "MSFT", "TSLA"], "price": [200.0, 430.0, 250.0],
                       "prev_close": [202.0, 425.0, 255.0], "day_change_pct": [0, 0, 0], "as_of": "2026-12-11", "source": "test"})


def load(text: str):
    return validate_transactions(read_csv(io.StringIO(text)))


def sample():
    return validate_transactions(read_csv(SAMPLE))[0]


# --------------------------------------------------------------------------- validation
def test_sample_validates_and_normalizes():
    tx = sample()
    assert len(tx) == 13
    assert set(tx["transaction_type"]) == {"Buy", "Sell"}  # "BUY"/"SELL" normalized
    assert tx["date"].is_monotonic_increasing


@pytest.mark.parametrize(
    "csv, message",
    [
        ("", "empty"),
        ("ticker,date,transaction_type,quantity,price\n", "no transaction rows"),
        ("ticker,date,quantity,price\nAAPL,2024-01-01,1,1\n", "transaction_type"),
        ("ticker,date,transaction_type,quantity,price\nAAPL,not-a-date,Buy,1,1\n", "Invalid date"),
        ("ticker,date,transaction_type,quantity,price\nAAPL,2024-01-01,Hold,1,1\n", "Buy or Sell"),
        ("ticker,date,transaction_type,quantity,price\nAAPL,2024-01-01,Buy,0,1\n", "quantity"),
        ("ticker,date,transaction_type,quantity,price\nAAPL,2024-01-01,Buy,1,-5\n", "price"),
    ],
)
def test_invalid_csvs_give_clear_errors(csv, message):
    with pytest.raises(ValidationError, match=message):
        load(csv)


def test_mixed_case_and_duplicates():
    tx, warnings = load("Ticker,Date,Transaction_Type,Quantity,Price\naapl,2024-01-01,bUy,1,10\naapl,2024-01-01,bUy,1,10\n")
    assert tx["ticker"].tolist() == ["AAPL", "AAPL"]
    assert tx["transaction_type"].tolist() == ["Buy", "Buy"]
    assert warnings and "duplicate" in warnings[0]


# --------------------------------------------------------------------------- FIFO
def test_fifo_matches_hand_calculation_on_kit_sample():
    h, realized = pm.fifo_holdings(sample())
    h = h.set_index("ticker")
    # AAPL: lots left 5@169.23 + 5@190.27
    assert h.loc["AAPL", "quantity"] == 10
    assert h.loc["AAPL", "cost_basis"] == pytest.approx(5 * 169.23 + 5 * 190.27)
    assert h.loc["AAPL", "avg_cost"] == pytest.approx(179.75)
    # MSFT: lots left 2@420.30 + 7@410.69
    assert h.loc["MSFT", "quantity"] == 9
    assert h.loc["MSFT", "cost_basis"] == pytest.approx(2 * 420.30 + 7 * 410.69)
    # TSLA: lots left 4@180.31
    assert h.loc["TSLA", "quantity"] == 4
    assert h.loc["TSLA", "avg_cost"] == pytest.approx(180.31)
    r = realized.set_index("ticker")
    # AAPL sells: 7@215.80 vs 7@185.07, then 4@195.58 vs 3@185.07 + 1@169.23
    assert r.loc["AAPL", "realized_gain"] == pytest.approx(7 * (215.80 - 185.07) + 4 * 195.58 - (3 * 185.07 + 169.23))


def test_oversell_and_sell_before_buy_raise():
    tx, _ = load("ticker,date,transaction_type,quantity,price\nAAPL,2024-01-01,Buy,5,10\nAAPL,2024-02-01,Sell,6,12\n")
    with pytest.raises(pm.PortfolioError, match="exceeds the 5 shares"):
        pm.fifo_holdings(tx)
    tx, _ = load("ticker,date,transaction_type,quantity,price\nAAPL,2024-02-01,Sell,1,12\nAAPL,2024-03-01,Buy,5,10\n")
    with pytest.raises(pm.PortfolioError, match="before any shares"):
        pm.fifo_holdings(tx)


def test_fully_sold_position_disappears():
    tx, _ = load("ticker,date,transaction_type,quantity,price\nAAPL,2024-01-01,Buy,5,10\nAAPL,2024-02-01,Sell,5,12\n")
    h, realized = pm.fifo_holdings(tx)
    assert h.empty
    assert realized.loc[0, "realized_gain"] == pytest.approx(10)


# --------------------------------------------------------------------------- metrics
def test_performance_totals_on_kit_sample():
    tx = sample()
    h, realized = pm.fifo_holdings(tx)
    priced = pm.holdings_with_prices(h, PRICES)
    p = pm.performance(tx, priced, realized, today=date(2026, 12, 11))
    assert p.total_investment == pytest.approx(15722.94)
    assert p.total_sells == pytest.approx(9637.44)
    assert p.current_value == pytest.approx(10 * 200 + 9 * 430 + 4 * 250)
    assert p.total_return == pytest.approx(9637.44 + 6870 - 15722.94)
    assert priced["allocation"].sum() == pytest.approx(1.0)
    # total return = realized + unrealized under FIFO
    assert p.total_return == pytest.approx(p.realized_gain + p.unrealized_gain)
    assert p.xirr is not None and -1 < p.xirr < 1


def test_xirr_known_values():
    assert pm.xirr([(date(2024, 1, 1), -100), (date(2024, 12, 31), 110)]) == pytest.approx(0.10, abs=1e-3)
    assert pm.xirr([(date(2024, 1, 1), -100), (date(2024, 1, 1), 50)]) is None  # zero time span
    assert pm.xirr([(date(2024, 1, 1), -100), (date(2025, 1, 1), -50)]) is None  # no sign change


def test_missing_price_excluded_and_xirr_skipped():
    tx = sample()
    h, realized = pm.fifo_holdings(tx)
    priced = pm.holdings_with_prices(h, PRICES[PRICES["ticker"] != "TSLA"])
    p = pm.performance(tx, priced, realized)
    assert p.current_value == pytest.approx(10 * 200 + 9 * 430)
    assert p.xirr is None and not p.priced_complete


# --------------------------------------------------------------------------- LLM wrapper
def test_missing_groq_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm.LLMUnavailable, match="GROQ_API_KEY"):
        llm.portfolio_summary("{}")


def test_groq_call_shape_and_empty_response(monkeypatch):
    sent = {}

    def fake_client(text):
        def create(**kw):
            sent.update(kw)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))

    monkeypatch.setattr(llm, "get_client", lambda: fake_client("All good."))
    out = llm.chat([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], "Am I concentrated?", '{"x": 1}')
    assert out == "All good."
    assert sent["messages"][0]["role"] == "system" and '{"x": 1}' in sent["messages"][0]["content"]
    assert sent["messages"][-1] == {"role": "user", "content": "Am I concentrated?"}
    monkeypatch.setattr(llm, "get_client", lambda: fake_client(""))
    with pytest.raises(llm.LLMUnavailable, match="empty"):
        llm.portfolio_summary("{}")
