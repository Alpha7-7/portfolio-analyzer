"""Headless runs of the real Streamlit app with an offline price snapshot and no Groq key."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.data_processing import read_csv, validate_transactions  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    snap = tmp_path / "prices.csv"
    pd.DataFrame({"ticker": ["AAPL", "MSFT", "TSLA"], "price": [200.0, 430.0, 250.0],
                  "prev_close": [202.0, 425.0, 255.0], "as_of": "2026-12-11"}).to_csv(snap, index=False)
    monkeypatch.setenv("PRICE_SNAPSHOT_CSV", str(snap))
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.chdir(ROOT)


def run(tx=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    if tx is not None:
        at.session_state["transactions"] = tx
    return at.run()


def test_no_upload_prompts_user():
    at = run()
    assert not at.exception
    assert any("Upload a transaction CSV" in i.value for i in at.info)


def test_all_four_tabs_render_with_sample():
    tx = validate_transactions(read_csv(ROOT / "data" / "sample_transactions.csv"))[0]
    at = run(tx)
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    labels = [m.label for m in at.metric]
    for needed in ["Total Current Portfolio Value", "Total Investment", "Total Sells", "Total Return", "XIRR"]:
        assert needed in labels
    values = {m.label: m.value for m in at.metric}
    assert values["Total Current Portfolio Value"] == "$6,870.00"
    assert values["Total Investment"] == "$15,722.94"
    # missing Groq key -> warnings, not crashes
    assert any("GROQ_API_KEY" in w.value for w in at.warning)


def test_oversell_shows_error():
    tx = validate_transactions(pd.DataFrame({"ticker": ["AAPL", "AAPL"], "date": ["2024-01-01", "2024-02-01"],
                                             "transaction_type": ["Buy", "Sell"], "quantity": ["1", "2"], "price": ["10", "12"]}))[0]
    at = run(tx)
    assert not at.exception
    assert any("exceeds" in e.value for e in at.error)
