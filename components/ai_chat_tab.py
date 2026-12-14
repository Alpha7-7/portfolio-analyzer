"""Tab 4: chat with an AI analyst grounded in the portfolio data."""

import streamlit as st

from components.shared import context_for
from utils import llm_agent as llm

SUGGESTIONS = [
    "Summarize my historical trading performance.",
    "Why is my portfolio down today?",
    "Which stocks are driving most of my gains?",
    "Am I over-concentrated in any stock?",
]


def render(a: dict):
    st.header("AI Analyst Chat")
    st.caption(f"Answers use only your transactions, FIFO holdings, yfinance prices and computed metrics. {llm.DISCLAIMER}")
    history = st.session_state["chat_history"]

    cols = st.columns(len(SUGGESTIONS))
    clicked = None
    for c, q in zip(cols, SUGGESTIONS):
        if c.button(q, width="stretch"):
            clicked = q

    for m in history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"].replace("$", "\\$"))

    with st.expander("Context sent to Groq with every question"):
        st.caption("The model sees only this JSON: your transactions, FIFO holdings, prices and computed metrics.")
        st.code(context_for(a), language="json")

    question = st.chat_input("Ask about your portfolio...") or clicked
    if not question:
        if not history:
            st.info("Ask a question below, or pick one of the suggestions above.")
        return

    with st.chat_message("user"):
        st.markdown(question.replace("$", "\\$"))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                # Prices (incl. previous close) were just fetched via yfinance, so daily moves are in the context.
                answer = llm.chat(history, question, context_for(a))
        except llm.LLMUnavailable as e:
            st.warning(f"AI analyst unavailable: {e}")
            return
        st.markdown(answer.replace("$", "\\$"))
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    st.session_state["chat_history"] = history
