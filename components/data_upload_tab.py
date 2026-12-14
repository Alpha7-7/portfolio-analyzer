"""Tab 1: CSV upload, validation, preview and stats."""

import hashlib

import streamlit as st

from utils.data_processing import SAMPLE_CSV, ValidationError, read_csv, upload_stats, validate_transactions


def _reset_derived_state():
    st.session_state["chat_history"] = []
    st.session_state["summary"] = None


def render():
    st.header("Data Upload")
    st.write("Upload a CSV with the headers `ticker,date,transaction_type,quantity,price` (transaction_type is Buy or Sell).")
    c1, c2 = st.columns([3, 1])
    with c1:
        file = st.file_uploader("Transaction history CSV", type=["csv"])
    with c2:
        st.download_button("Download sample CSV", SAMPLE_CSV, "sample_transactions.csv", "text/csv")

    if file is not None:
        digest = hashlib.md5(file.getvalue()).hexdigest()
        if st.session_state.get("upload_digest") != digest:
            try:
                clean, warnings = validate_transactions(read_csv(file))
            except ValidationError as e:
                st.session_state.update(transactions=None, upload_digest=None, upload_warnings=[])
                _reset_derived_state()
                st.error(f"**This CSV can't be used.** {e}")
                return
            st.session_state.update(transactions=clean, upload_digest=digest, upload_warnings=warnings)
            _reset_derived_state()

    tx = st.session_state.get("transactions")
    if tx is None:
        st.info("No data yet. Upload a CSV to continue.")
        return

    for w in st.session_state.get("upload_warnings", []):
        st.warning(w)

    s = upload_stats(tx)
    m = st.columns([1, 1, 2, 1, 1])
    m[0].metric("Transactions", s["transactions"])
    m[1].metric("Unique tickers", s["tickers"])
    m[2].metric("Date range", f"{s['first_date']:%Y-%m-%d} → {s['last_date']:%Y-%m-%d}")
    m[3].metric("Buy transactions", s["buys"])
    m[4].metric("Sell transactions", s["sells"])

    st.subheader("Cleaned transactions")
    st.dataframe(
        tx,
        hide_index=True,
        width="stretch",
        column_config={
            "date": st.column_config.DateColumn("Date"),
            "ticker": "Ticker",
            "transaction_type": "Type",
            "quantity": st.column_config.NumberColumn("Quantity", format="%.4g"),
            "price": st.column_config.NumberColumn("Price", format="$%.2f"),
            "amount": st.column_config.NumberColumn("Amount", format="dollar"),
        },
    )
