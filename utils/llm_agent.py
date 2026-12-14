"""Groq LLM wrapper: portfolio summary and grounded chat."""

from __future__ import annotations

import json
import os

DEFAULT_MODEL = "llama-3.1-8b-instant"
DISCLAIMER = "This is informational only, not financial advice."

SYSTEM_PROMPT = f"""You are a careful portfolio analyst assistant for one individual investor.
Rules:
- Use ONLY the portfolio data in the JSON context: transactions, FIFO holdings, prices from yfinance, and computed metrics.
- Never invent market news, events or reasons for price moves. If asked why something moved, explain it using the
  per-holding daily changes in the context (which holdings moved and by how much), and say that you don't have news data.
- If the data can't answer the question, say so plainly.
- Quote numbers from the context; don't recompute them differently.
- No buy/sell recommendations. You may point out general risks such as concentration.
- Be concise and practical.
- End every answer with: "{DISCLAIMER}"
"""


class LLMUnavailable(RuntimeError):
    """Raised for a missing key, a failed API call or an empty response. The message is shown to the user."""


def model_name() -> str:
    return os.environ.get("GROQ_MODEL", DEFAULT_MODEL)


def get_client():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        raise LLMUnavailable("GROQ_API_KEY is not set. Add it to your .env file to enable AI features.")
    try:
        from groq import Groq
    except ImportError as e:  # pragma: no cover
        raise LLMUnavailable("The groq package is not installed. Run: uv add groq") from e
    return Groq(api_key=key)


def build_context(stats: dict, holdings: list[dict], perf: dict, realized: list[dict], transactions: list[dict]) -> str:
    return json.dumps(
        {"upload_stats": stats, "current_holdings": holdings, "performance": perf,
         "realized_by_ticker": realized, "transactions": transactions},
        default=str, indent=1,
    )


def _complete(messages: list[dict], max_tokens: int = 600) -> str:
    client = get_client()
    try:
        resp = client.chat.completions.create(model=model_name(), messages=messages, temperature=0.2, max_tokens=max_tokens)
    except Exception as e:
        raise LLMUnavailable(f"Groq API call failed: {e}") from e
    text = (resp.choices[0].message.content or "").strip() if resp and resp.choices else ""
    if not text:
        raise LLMUnavailable("Groq returned an empty response. Try again.")
    return text


def portfolio_summary(context: str) -> str:
    prompt = (
        "In 2-3 sentences, summarize the health of the current holdings: total value, unrealized gain or loss, "
        "and concentration risk if one or a few stocks dominate the allocation. Use only current_holdings and "
        "performance.current_value from the context.\n\nCONTEXT:\n" + context
    )
    return _complete([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}], max_tokens=250)


def chat(history: list[dict], question: str, context: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\nPORTFOLIO CONTEXT (JSON):\n" + context}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-10:]]
    messages.append({"role": "user", "content": question})
    return _complete(messages)
