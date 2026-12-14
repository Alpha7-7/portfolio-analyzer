"""Tab 3: lifetime metrics, XIRR, cashflow chart and transaction table."""

import plotly.graph_objects as go
import streamlit as st

from components.shared import SERIES, fmt_pct, fmt_usd
from utils import portfolio_math as pm


def render(a: dict):
    st.header("Historical Performance")
    p = a["perf"]
    m = st.columns(5)
    m[0].metric("Total Investment", fmt_usd(p.total_investment), help="Cash spent on all Buy transactions")
    m[1].metric("Total Sells", fmt_usd(p.total_sells), help="Cash received from all Sell transactions")
    m[2].metric("Current Portfolio Value", fmt_usd(p.current_value))
    m[3].metric("Total Return", fmt_usd(p.total_return), fmt_pct(p.total_return_pct),
                help="Total Sells + Current Portfolio Value - Total Investment")
    m[4].metric("XIRR", fmt_pct(p.xirr) if p.xirr is not None else "n/a",
                help="Annualized return using the dates of every buy, sell, and today's portfolio value")

    if p.xirr is None:
        reason = "some holdings have no current price" if not p.priced_complete else "the cashflows don't allow a solution"
        st.warning(f"XIRR can't be calculated because {reason}.")
    if a["missing_prices"]:
        st.warning(f"Current value excludes {', '.join(a['missing_prices'])} (no price available), so Total Return is understated.")

    c = st.columns(2)
    c[0].metric("Realized gain (FIFO)", fmt_usd(p.realized_gain))
    c[1].metric("Unrealized gain", fmt_usd(p.unrealized_gain))

    st.subheader("Cumulative cashflows")
    cf = pm.cumulative_cashflows(a["tx"])
    fig = go.Figure()
    fig.add_scatter(x=cf["date"], y=cf["invested"], name="Total invested", line=dict(color=SERIES[0], width=2, shape="hv"))
    fig.add_scatter(x=cf["date"], y=cf["proceeds"], name="Total sale proceeds", line=dict(color=SERIES[1], width=2, shape="hv"))
    fig.add_scatter(x=cf["date"], y=cf["net_invested"], name="Net cash invested", line=dict(color=SERIES[2], width=2, shape="hv"))
    fig.update_layout(height=360, hovermode="x unified", yaxis_tickprefix="$", yaxis_tickformat=",.0f",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08, x=0),
                      plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#e6e6e6")
    st.plotly_chart(fig, width="stretch")

    if len(a["realized"]):
        st.subheader("Realized results by ticker (FIFO)")
        st.dataframe(a["realized"], hide_index=True, width="stretch", column_config={
            "ticker": "Ticker", "shares_sold": st.column_config.NumberColumn("Shares sold", format="%.4g"),
            "proceeds": st.column_config.NumberColumn("Proceeds", format="dollar"),
            "cost_of_sold": st.column_config.NumberColumn("FIFO cost of shares sold", format="dollar"),
            "realized_gain": st.column_config.NumberColumn("Realized gain", format="dollar")})

    st.subheader("Transaction history")
    st.dataframe(a["tx"], hide_index=True, width="stretch", column_config={
        "date": st.column_config.DateColumn("Date"), "ticker": "Ticker", "transaction_type": "Type",
        "quantity": st.column_config.NumberColumn("Quantity", format="%.4g"),
        "price": st.column_config.NumberColumn("Price", format="$%.2f"),
        "amount": st.column_config.NumberColumn("Amount", format="dollar")})
