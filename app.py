"""Stock Portfolio Analyzer: a Streamlit app built with AI-assisted (vibe) coding.

Run:  streamlit run app.py
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import insights as I

DATA_DIR = Path(__file__).parent / "data"

# Validated categorical palette (fixed order, colour follows the entity)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, RED, GRAY = "#257de0", "#ec4647", "#efefef"
DIVERGING = [[0.0, RED], [0.5, GRAY], [1.0, BLUE]]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

st.set_page_config(page_title="Stock Portfolio Analyzer", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 2rem;}
      [data-testid="stMetricValue"] {font-size: 1.6rem;}
      [data-testid="stMetricLabel"] p {color: #666666;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=TEXT, size=13),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_color=TEXT),
        barcornerradius=4,
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED)
    return fig


def color_map(names) -> dict:
    """Stable colour per name: sorted order, so filtering never repaints survivors."""
    names = sorted(set(names))
    return {n: SERIES[i] if i < len(SERIES) else "#9c9c9c" for i, n in enumerate(names)}


def bar_range(values, pad: float = 0.22) -> list[float]:
    """x-axis range with room for outside labels on both ends of a horizontal bar chart."""
    lo, hi = float(min(0, np.min(values))), float(max(0, np.max(values)))
    span = (hi - lo) or 1.0
    return [lo - pad * span if lo < 0 else 0, hi + pad * span]


def label_positions(x: pd.Series, y: pd.Series) -> list[str]:
    """Label above each point, except the lower point of a close pair, which labels below."""
    xs, ys = x.to_numpy(), y.to_numpy()
    sx = (np.nanmax(xs) - np.nanmin(xs)) or 1
    sy = (np.nanmax(ys) - np.nanmin(ys)) or 1
    pos = ["top center"] * len(xs)
    for i in range(len(xs)):
        for j in range(len(xs)):
            close = i != j and abs(xs[i] - xs[j]) / sx < 0.15 and abs(ys[i] - ys[j]) / sy < 0.12
            if close and (ys[i] < ys[j] or (ys[i] == ys[j] and i > j)):
                pos[i] = "bottom center"  # lower point of a close pair labels below
    return pos


def money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def pct(x: float, signed: bool = True) -> str:
    if x is None or np.isnan(x):
        return "n/a"
    return f"{x:+.2%}" if signed else f"{x:.2%}"


@st.cache_data(show_spinner=False)
def load_sample():
    p = A.normalize_prices(pd.read_csv(DATA_DIR / "sample_prices.csv"))
    h = pd.read_csv(DATA_DIR / "sample_holdings.csv")
    return p, h


@st.cache_data(show_spinner="Downloading prices from Yahoo Finance...", ttl=3600)
def load_live(tickers: tuple[str, ...], start: date):
    import yfinance as yf  # optional dependency

    raw = yf.download(list(tickers), start=start, auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise A.DataError("Yahoo Finance returned no data. Check the tickers or try again later.")
    return A.yfinance_to_long(raw)


# --------------------------------------------------------------------------- #
# Sidebar: data source
# --------------------------------------------------------------------------- #
st.sidebar.title("📈 Portfolio Analyzer")
source = st.sidebar.radio(
    "Data source",
    ["Sample portfolio", "Upload CSVs", "Live prices (yfinance)"],
    help="Sample prices are simulated for a reproducible demo. Live mode pulls real prices for your holdings.",
)

try:
    sample_prices, sample_holdings = load_sample()
    if source == "Sample portfolio":
        prices, holdings_raw = sample_prices, sample_holdings
    elif source == "Upload CSVs":
        hf = st.sidebar.file_uploader("Holdings CSV", type="csv", help="Ticker, Shares, AvgCost; optional PurchaseDate, Company, Sector")
        pf = st.sidebar.file_uploader("Prices CSV", type="csv", help="Long (Date, Ticker, Close) or wide (Date + one column per ticker)")
        with st.sidebar.expander("CSV templates"):
            st.download_button("Holdings template", sample_holdings.to_csv(index=False), "holdings.csv", "text/csv")
            st.download_button(
                "Prices template",
                sample_prices.assign(Date=sample_prices["Date"].dt.strftime("%Y-%m-%d")).to_csv(index=False),
                "prices.csv",
                "text/csv",
            )
        if not (hf and pf):
            st.info("Upload a **holdings** CSV and a **prices** CSV in the sidebar, or switch to the sample portfolio.")
            st.stop()
        prices = A.normalize_prices(pd.read_csv(pf))
        holdings_raw = pd.read_csv(hf)
    else:
        hf = st.sidebar.file_uploader("Holdings CSV (optional)", type="csv", help="Defaults to the sample holdings")
        holdings_raw = pd.read_csv(hf) if hf else sample_holdings
        tickers = sorted(set(holdings_raw["Ticker"].astype(str).str.upper().str.strip()) | {"SPY"})
        earliest = pd.to_datetime(holdings_raw.get("PurchaseDate"), errors="coerce").min()
        start = (earliest if pd.notna(earliest) else pd.Timestamp.today() - pd.DateOffset(years=2)).date()
        try:
            prices = load_live(tuple(tickers), start - timedelta(days=7))
        except ImportError:
            st.error("Live mode needs yfinance: `pip install yfinance`")
            st.stop()

    holdings_all = A.normalize_holdings(holdings_raw, prices)
except A.DataError as e:
    st.error(f"**Couldn't read your data.** {e}")
    st.stop()
except Exception as e:  # network errors, malformed files
    st.error(f"**Something went wrong loading data:** {e}")
    st.stop()

wide_all = A.to_wide(prices)

# --------------------------------------------------------------------------- #
# Sidebar: filters
# --------------------------------------------------------------------------- #
st.sidebar.divider()
st.sidebar.subheader("Filters")

min_d, max_d = wide_all.index.min().date(), wide_all.index.max().date()
presets = {"1M": 30, "3M": 91, "6M": 182, "YTD": None, "1Y": 365, "All": 0}
preset = st.sidebar.segmented_control("Period", list(presets), default="All")
if preset == "YTD":
    default_start = max(min_d, date(max_d.year, 1, 1))
elif preset and presets[preset]:
    default_start = max(min_d, max_d - timedelta(days=presets[preset]))
else:
    default_start = min_d
picked = st.sidebar.date_input("Date range", (default_start, max_d), min_value=min_d, max_value=max_d, key=f"dr_{preset}")
start_d, end_d = (picked if isinstance(picked, tuple) and len(picked) == 2 else (default_start, max_d))

sectors_all = sorted(holdings_all["Sector"].unique())
sel_sectors = st.sidebar.multiselect("Sectors", sectors_all, default=sectors_all)
tick_options = sorted(holdings_all.loc[holdings_all["Sector"].isin(sel_sectors), "Ticker"])
sel_tickers = st.sidebar.multiselect("Holdings", tick_options, default=tick_options)

bench_options = [t for t in wide_all.columns if t not in holdings_all["Ticker"].values] or list(wide_all.columns)
benchmark = st.sidebar.selectbox(
    "Benchmark", ["None"] + bench_options, index=1 + bench_options.index("SPY") if "SPY" in bench_options else 0
)
rf = st.sidebar.number_input("Risk-free rate (annual %)", 0.0, 15.0, 4.0, 0.25) / 100

if source == "Sample portfolio":
    st.sidebar.caption("Sample prices are **simulated** (not real market data) so the demo is reproducible.")

# --------------------------------------------------------------------------- #
# Apply filters
# --------------------------------------------------------------------------- #
wide = wide_all.loc[pd.Timestamp(start_d) : pd.Timestamp(end_d)]
holdings = holdings_all[
    holdings_all["Ticker"].isin(sel_tickers) & (holdings_all["PurchaseDate"] <= pd.Timestamp(end_d))
].reset_index(drop=True)

st.title("Stock Portfolio Analyzer")

if holdings.empty or len(wide) < 2:
    st.warning(
        "**No data for these filters.** Select at least one holding and a date range "
        "of two or more trading days that includes a purchase date."
    )
    st.stop()

port = A.portfolio_series(wide, holdings)
if len(port) < 2:
    st.warning("**Not enough history in this window.** Widen the date range to see performance.")
    st.stop()

wide = wide.loc[port.index[0] :]
table = A.holdings_table(wide, holdings)
bench_ret = wide[benchmark].pct_change() if benchmark != "None" else None
summary = A.summarize(port, table, bench_ret, rf)
contrib = A.contribution(wide, holdings)
sector_w = table.groupby("Sector")["Weight"].sum().sort_values(ascending=False)
sector_colors = color_map(holdings_all["Sector"])
returns = port["Return"].iloc[1:]

st.caption(
    f"{len(holdings)} holdings · {summary.start:%b %d, %Y} to {summary.end:%b %d, %Y}"
    + (f" · benchmark {benchmark}" if benchmark != "None" else "")
)

# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
k = st.columns(4)
k[0].metric("Market value", money(summary.value), f"{money(summary.day_change)} ({pct(summary.day_change_pct)}) today")
k[1].metric("Unrealized P&L", money(summary.unrealized_pl), pct(summary.unrealized_pct))
k[2].metric(
    "Period return (TWR)",
    pct(summary.period_return),
    None if np.isnan(summary.benchmark_return) else f"{(summary.period_return - summary.benchmark_return):+.2%} vs {benchmark}",
)
k[3].metric("Max drawdown", pct(summary.max_dd), help="Largest peak-to-trough fall in the window", delta_color="off")

k2 = st.columns(4)
k2[0].metric("Annualized return", pct(summary.ann_return))
k2[1].metric("Annualized volatility", pct(summary.ann_vol, signed=False))
k2[2].metric("Sharpe ratio", "n/a" if np.isnan(summary.sharpe) else f"{summary.sharpe:.2f}", help=f"Risk-free rate {rf:.2%}")
k2[3].metric("Beta", "n/a" if np.isnan(summary.beta) else f"{summary.beta:.2f}", help=f"Sensitivity to {benchmark}")

tabs = st.tabs(["Performance", "Allocation", "Risk", "Holdings", "AI insights"])

# --------------------------------------------------------------------------- #
# Performance
# --------------------------------------------------------------------------- #
with tabs[0]:
    st.subheader("Growth of $100")
    fig = go.Figure()
    fig.add_scatter(
        x=returns.index, y=A.growth_index(returns), name="Portfolio", line=dict(color=SERIES[0], width=2),
        hovertemplate="%{y:.1f}<extra>Portfolio</extra>",
    )
    if bench_ret is not None:
        b = bench_ret.reindex(returns.index)
        fig.add_scatter(
            x=b.index, y=A.growth_index(b), name=benchmark, line=dict(color=SERIES[1], width=2),
            hovertemplate="%{y:.1f}<extra>" + benchmark + "</extra>",
        )
    fig.update_layout(hovermode="x unified", yaxis_title="Index (start = 100)")
    st.plotly_chart(style(fig), width="stretch")
    st.caption("Time-weighted: new purchases are treated as deposits, not gains.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Market value")
        fig = go.Figure(
            go.Scatter(
                x=port.index, y=port["Value"], line=dict(color=SERIES[0], width=2), fill="tozeroy",
                fillcolor="rgba(37,125,224,0.10)", hovertemplate="$%{y:,.0f}<extra></extra>",
            )
        )
        fig.update_layout(hovermode="x unified", yaxis_tickprefix="$", yaxis_tickformat=",.0f")
        st.plotly_chart(style(fig, 320, legend=False), width="stretch")
    with c2:
        st.subheader("P&L contribution by holding")
        colors = [BLUE if v >= 0 else RED for v in contrib.values]
        fig = go.Figure(
            go.Bar(
                x=contrib.values, y=contrib.index, orientation="h", marker_color=colors,
                text=[money(v) for v in contrib.values], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: $%{x:,.0f}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_tickprefix="$", xaxis_tickformat=",.0f", xaxis_range=bar_range(contrib.values, 0.3))
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(style(fig, 320, legend=False), width="stretch")

    st.subheader("Monthly returns")
    mt = A.monthly_returns(returns)
    if mt.empty:
        st.info("Not enough data for a monthly table.")
    else:
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        mt = mt.reindex(columns=range(1, 13))
        lim = float(np.nanmax(np.abs(mt.values))) or 0.01
        fig = go.Figure(
            go.Heatmap(
                z=mt.values, x=months, y=[str(y) for y in mt.index], colorscale=DIVERGING, zmin=-lim, zmax=lim,
                text=[[("" if np.isnan(v) else f"{v:+.1%}") for v in row] for row in mt.values],
                texttemplate="%{text}", xgap=2, ygap=2, colorbar=dict(tickformat="+.0%", title=None),
                hovertemplate="%{x} %{y}: %{z:+.2%}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", showgrid=False)
        st.plotly_chart(style(fig, 90 + 46 * len(mt), legend=False), width="stretch")

# --------------------------------------------------------------------------- #
# Allocation
# --------------------------------------------------------------------------- #
with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("By holding")
        t = table.sort_values("Weight")
        fig = go.Figure(
            go.Bar(
                x=t["Weight"], y=t["Ticker"], orientation="h", marker_color=[sector_colors[s] for s in t["Sector"]],
                text=[f"{w:.1%}" for w in t["Weight"]], textposition="outside", cliponaxis=False,
                customdata=np.stack([t["Company"], t["Sector"], t["MarketValue"]], axis=1),
                hovertemplate="<b>%{y}</b> %{customdata[0]}<br>%{customdata[1]}<br>%{x:.1%} · $%{customdata[2]:,.0f}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_tickformat=".0%", xaxis_range=bar_range(t["Weight"]))
        st.plotly_chart(style(fig, 40 + 34 * len(t), legend=False), width="stretch")
        st.caption("Bars are coloured by sector (see right).")
    with c2:
        st.subheader("By sector")
        s = sector_w.sort_values()
        fig = go.Figure(
            go.Bar(
                x=s.values, y=s.index, orientation="h", marker_color=[sector_colors[n] for n in s.index],
                text=[f"{w:.1%}" for w in s.values], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:.1%}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_tickformat=".0%", xaxis_range=bar_range(s.values))
        st.plotly_chart(style(fig, 40 + 34 * max(len(s), 3), legend=False), width="stretch")
        top_name, top_w = sector_w.index[0], sector_w.iloc[0]
        if top_w > 0.4:
            st.warning(f"⚠️ **Concentration:** {top_name} is {top_w:.0%} of the portfolio.")

# --------------------------------------------------------------------------- #
# Risk
# --------------------------------------------------------------------------- #
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Drawdown")
        _, dd = A.max_drawdown(returns)
        fig = go.Figure(
            go.Scatter(
                x=dd.index, y=dd, line=dict(color=RED, width=2), fill="tozeroy", fillcolor="rgba(236,70,71,0.12)",
                hovertemplate="%{y:.1%}<extra></extra>",
            )
        )
        fig.update_layout(hovermode="x unified", yaxis_tickformat=".0%")
        st.plotly_chart(style(fig, 320, legend=False), width="stretch")
    with c2:
        st.subheader("Rolling 1-month volatility")
        rv = A.rolling_vol(returns).dropna()
        fig = go.Figure()
        fig.add_scatter(x=rv.index, y=rv, name="Portfolio", line=dict(color=SERIES[0], width=2), hovertemplate="%{y:.1%}<extra>Portfolio</extra>")
        if bench_ret is not None:
            brv = A.rolling_vol(bench_ret.reindex(returns.index)).dropna()
            fig.add_scatter(x=brv.index, y=brv, name=benchmark, line=dict(color=SERIES[1], width=2), hovertemplate="%{y:.1%}<extra>" + benchmark + "</extra>")
        fig.update_layout(hovermode="x unified", yaxis_tickformat=".0%")
        st.plotly_chart(style(fig, 320), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Correlation between holdings")
        if len(holdings) < 2:
            st.info("Select two or more holdings to see correlations.")
        else:
            corr = A.asset_returns(wide, holdings["Ticker"].tolist()).corr()
            fig = go.Figure(
                go.Heatmap(
                    z=corr.values, x=corr.columns, y=corr.index, colorscale=DIVERGING, zmin=-1, zmax=1,
                    text=np.round(corr.values, 2), texttemplate="%{text}", xgap=2, ygap=2,
                    hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
                )
            )
            fig.update_yaxes(autorange="reversed", showgrid=False)
            st.plotly_chart(style(fig, 420, legend=False), width="stretch")
    with c4:
        st.subheader("Risk vs return by holding")
        ar = A.asset_returns(wide, holdings["Ticker"].tolist())
        rr = pd.DataFrame(
            {"Return": [A.annualized_return(ar[t]) for t in ar], "Vol": [A.annualized_vol(ar[t]) for t in ar]}, index=ar.columns
        ).join(table.set_index("Ticker")[["Sector", "Weight"]])
        rr["LabelPos"] = label_positions(rr["Vol"], rr["Return"])
        fig = go.Figure()
        for sec, grp in rr.groupby("Sector"):
            fig.add_scatter(
                x=grp["Vol"], y=grp["Return"], mode="markers+text", name=sec, text=grp.index, textposition=grp["LabelPos"].tolist(),
                marker=dict(color=sector_colors[sec], size=10 + 40 * grp["Weight"], line=dict(color="white", width=2)),
                hovertemplate="<b>%{text}</b><br>Return %{y:.1%}<br>Volatility %{x:.1%}<extra>" + sec + "</extra>",
            )
        xpad = (rr["Vol"].max() - rr["Vol"].min()) * 0.1 or 0.02
        ypad = (rr["Return"].max() - rr["Return"].min()) * 0.12 or 0.02
        fig.update_layout(
            xaxis_title="Annualized volatility", yaxis_title="Annualized return", xaxis_tickformat=".0%", yaxis_tickformat=".0%",
            xaxis_range=[rr["Vol"].min() - xpad, rr["Vol"].max() + xpad],
            yaxis_range=[rr["Return"].min() - ypad, rr["Return"].max() + ypad],
        )
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        st.plotly_chart(style(fig, 420), width="stretch")
        st.caption("Bubble size = portfolio weight.")

# --------------------------------------------------------------------------- #
# Holdings table
# --------------------------------------------------------------------------- #
with tabs[3]:
    st.subheader("Holdings")
    q = st.text_input("Search", placeholder="Ticker, company or sector")
    view = table.copy()
    if q:
        m = view[["Ticker", "Company", "Sector"]].apply(lambda col: col.str.contains(q, case=False, na=False)).any(axis=1)
        view = view[m]
    if view.empty:
        st.info(f"No holdings match “{q}”.")
    else:
        st.dataframe(
            view[["Ticker", "Company", "Sector", "Shares", "AvgCost", "Price", "DayChangePct", "MarketValue", "CostBasis", "UnrealizedPL", "UnrealizedPct", "Weight", "PurchaseDate"]],
            hide_index=True,
            width="stretch",
            column_config={
                "AvgCost": st.column_config.NumberColumn("Avg cost", format="$%.2f"),
                "Price": st.column_config.NumberColumn(format="$%.2f"),
                "DayChangePct": st.column_config.NumberColumn("Day %", format="percent"),
                "MarketValue": st.column_config.NumberColumn("Market value", format="dollar"),
                "CostBasis": st.column_config.NumberColumn("Cost basis", format="dollar"),
                "UnrealizedPL": st.column_config.NumberColumn("Unrealized P&L", format="dollar"),
                "UnrealizedPct": st.column_config.NumberColumn("Unrealized %", format="percent"),
                "Weight": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "PurchaseDate": st.column_config.DateColumn("Purchased"),
            },
        )
        st.download_button("Download as CSV", view.to_csv(index=False), "holdings_snapshot.csv", "text/csv")

# --------------------------------------------------------------------------- #
# AI insights
# --------------------------------------------------------------------------- #
with tabs[4]:
    st.subheader("Portfolio insights")
    facts = I.build_facts(summary, table, contrib, sector_w)
    use_claude = I.claude_available(st.secrets if hasattr(st, "secrets") else None)

    if use_claude:
        st.caption(f"Written by Claude ({I.MODEL}) from the numbers on this page only.")
        cache_key = str(sorted(facts.items(), key=lambda kv: kv[0]))
        if st.button("Generate insights", type="primary") or st.session_state.get("ai_key") == cache_key:
            if st.session_state.get("ai_key") != cache_key:
                with st.spinner("Asking Claude..."):
                    try:
                        st.session_state["ai_text"] = I.claude_insights(facts, st.secrets)
                        st.session_state["ai_key"] = cache_key
                    except Exception as e:
                        st.error(f"Claude call failed ({e}). Showing rule-based insights instead.")
                        st.session_state.pop("ai_key", None)
                        for line in I.rule_based(facts):
                            st.markdown(f"- {line}")
            if st.session_state.get("ai_key") == cache_key:
                st.markdown(st.session_state["ai_text"])
    else:
        st.caption("Rule-based insights. Set `ANTHROPIC_API_KEY` to have Claude write them instead.")
        for line in I.rule_based(facts):
            st.markdown(f"- {line}")

    with st.expander("Numbers sent to the model"):
        st.json(facts)
    st.caption("For education only. Not financial advice.")
