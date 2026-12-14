"""Smoke tests: run the real Streamlit script headlessly and check it renders."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _run(**session):
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in session.items():
        at.session_state[k] = v
    return at.run()


def test_sample_portfolio_renders_without_errors():
    at = _run()
    assert not at.exception, at.exception
    assert not at.error
    labels = [m.label for m in at.metric]
    assert "Market value" in labels and "Sharpe ratio" in labels
    assert len(at.tabs) == 5


def test_deselecting_all_holdings_shows_empty_state():
    at = _run()
    at.sidebar.multiselect[1].set_value([]).run()
    assert not at.exception
    assert any("No data for these filters" in w.value for w in at.warning)


def test_sector_filter_narrows_holdings():
    at = _run()
    at.sidebar.multiselect[0].set_value(["Technology"]).run()
    assert not at.exception
    assert "4 holdings" in at.caption[0].value


def test_short_window_still_renders():
    at = _run()
    at.sidebar.segmented_control[0].set_value("1M").run()
    assert not at.exception, at.exception
    assert not at.error
