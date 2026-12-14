"""Tab 2: current holdings (FIFO), allocation pie, value metric and AI health summary."""

import hashlib

import plotly.graph_objects as go
import streamlit as st

from utils import llm_agent as llm
from components.shared import color_for, context_for, fmt_pct, fmt_usd


def render(a: dict):
    st.header("Consolidated Portfolio View")
    h = a["holdings"]
    if h.empty:
        st.info("All positions have been fully sold, so there are no current holdings. See Historical Performance for results.")
        return
    if a["missing_prices"]:
        st.warning(f"No current price found for: {', '.join(a['missing_prices'])}. Those holdings are excluded from value and allocation.")
    src = a["prices"]["source"].iloc[0] if len(a["prices"]) else "n/a"
    as_of = a["prices"]["as_of"].max() if len(a["prices"]) else "n/a"

    perf = a["perf"]
    m = st.columns(3)
    m[0].metric("Total Current Portfolio Value", fmt_usd(perf.current_value))
    m[1].metric("Unrealized Gain/Loss", fmt_usd(perf.unrealized_gain),
                fmt_pct(perf.unrealized_gain / h["cost_basis"][h["price"].notna()].sum()) if h["price"].notna().any() else None)
    day = h["day_change_value"].sum(skipna=True)
    m[2].metric("Change since previous close", fmt_usd(day))
    st.caption(f"Prices: {src}, as of {as_of}.")

    c1, c2 = st.columns([2, 3])
    with c1:
        st.subheader("Allocation")
        p = h[h["market_value"].notna()]
        color_for.tickers = sorted(h["ticker"])
        fig = go.Figure(go.Pie(labels=p["ticker"], values=p["market_value"], hole=0.45, sort=False,
                               marker=dict(colors=[color_for(t) for t in p["ticker"]], line=dict(color="white", width=2)),
                               texttemplate="%{label}<br>%{percent}", hovertemplate="%{label}: $%{value:,.2f} (%{percent})<extra></extra>"))
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("AI portfolio health summary")
        ctx = context_for(a)
        key = hashlib.md5(ctx.encode()).hexdigest()
        cached = st.session_state.get("summary")
        if cached and cached[0] == key:
            st.info(cached[1])
        else:
            try:
                with st.spinner("Asking Groq for a summary..."):
                    text = llm.portfolio_summary(ctx)
                st.session_state["summary"] = (key, text)
                st.info(text)
            except llm.LLMUnavailable as e:
                st.warning(f"AI summary unavailable: {e}")
        if st.button("Regenerate summary"):
            st.session_state["summary"] = None
            st.rerun()
        st.caption(f"Model: {llm.model_name()} via Groq. {llm.DISCLAIMER}")

    st.subheader("Holdings")
    st.dataframe(
        h[["ticker", "quantity", "avg_cost", "price", "market_value", "unrealized_gain", "unrealized_pct", "allocation"]],
        hide_index=True,
        width="stretch",
        column_config={
            "ticker": "Ticker Symbol",
            "quantity": st.column_config.NumberColumn("Current Quantity", format="%.4g"),
            "avg_cost": st.column_config.NumberColumn("Avg Cost Basis (FIFO)", format="$%.2f"),
            "price": st.column_config.NumberColumn("Current Price", format="$%.2f"),
            "market_value": st.column_config.NumberColumn("Current Market Value", format="dollar"),
            "unrealized_gain": st.column_config.NumberColumn("Unrealized Gain ($)", format="dollar"),
            "unrealized_pct": st.column_config.NumberColumn("Unrealized Gain (%)", format="percent"),
            "allocation": st.column_config.NumberColumn("Allocation", format="percent"),
        },
    )
