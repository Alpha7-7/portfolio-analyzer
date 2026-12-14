"""Plain-English portfolio insights.

Uses Claude when ANTHROPIC_API_KEY is set (environment or Streamlit secrets);
otherwise falls back to rule-based insights, so the app always works offline.
"""

from __future__ import annotations

import json
import math
import os

import pandas as pd

from analytics import Summary

MODEL = "claude-sonnet-5-5"


def _pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1%}"


def _usd(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def md_safe(text: str) -> str:
    """Escape $ so Streamlit markdown doesn't render dollar amounts as LaTeX."""
    return text.replace("\\$", "$").replace("$", "\\$")


def build_facts(s: Summary, table: pd.DataFrame, contrib: pd.Series, sector_w: pd.Series) -> dict:
    """The only numbers the model sees. Keeps the prompt grounded and auditable."""
    return {
        "window": f"{s.start:%Y-%m-%d} to {s.end:%Y-%m-%d}",
        "market_value_usd": round(s.value, 2),
        "cost_basis_usd": round(s.cost_basis, 2),
        "unrealized_pl_pct": round(s.unrealized_pct, 4),
        "period_return_twr": round(s.period_return, 4),
        "benchmark_return": None if math.isnan(s.benchmark_return) else round(s.benchmark_return, 4),
        "annualized_return": round(s.ann_return, 4),
        "annualized_volatility": round(s.ann_vol, 4),
        "sharpe": None if math.isnan(s.sharpe) else round(s.sharpe, 2),
        "max_drawdown": round(s.max_dd, 4),
        "beta_vs_benchmark": None if math.isnan(s.beta) else round(s.beta, 2),
        "positions": [
            {
                "ticker": r.Ticker,
                "sector": r.Sector,
                "weight": round(r.Weight, 4),
                "unrealized_pct": round(r.UnrealizedPct, 4),
            }
            for r in table.itertuples()
        ],
        "top_contributors_usd": {k: round(v, 2) for k, v in contrib.sort_values(ascending=False).head(3).items()},
        "top_detractors_usd": {k: round(v, 2) for k, v in contrib.head(3).items() if v < 0},
        "sector_weights": {k: round(v, 4) for k, v in sector_w.items()},
    }


def rule_based(facts: dict) -> list[str]:
    out = []
    pr, br = facts["period_return_twr"], facts["benchmark_return"]
    if br is not None:
        gap = pr - br
        verb = "beat" if gap >= 0 else "lagged"
        out.append(f"**Performance:** the portfolio returned {_pct(pr)} vs {_pct(br)} for the benchmark, so it {verb} it by {abs(gap):.1%}.")
    else:
        out.append(f"**Performance:** the portfolio returned {_pct(pr)} over {facts['window']}.")

    top = max(facts["positions"], key=lambda p: p["weight"])
    sectors = facts["sector_weights"]
    top_sector, top_sector_w = max(sectors.items(), key=lambda kv: kv[1])
    conc = f"**Concentration:** {top['ticker']} is the largest position at {top['weight']:.0%}; {top_sector} makes up {top_sector_w:.0%} of the portfolio."
    if top_sector_w > 0.5 or top["weight"] > 0.25:
        conc += " That's a concentrated bet, so one name or sector drives most of the outcome."
    out.append(conc)

    if facts["top_contributors_usd"]:
        name, amt = next(iter(facts["top_contributors_usd"].items()))
        line = f"**Drivers:** {name} added the most ({_usd(amt)})"
        if facts["top_detractors_usd"]:
            dname, damt = next(iter(facts["top_detractors_usd"].items()))
            line += f"; {dname} cost the most ({_usd(damt)})"
        out.append(line + ".")

    risk = f"**Risk:** {facts['annualized_volatility']:.0%} annualized volatility, worst drawdown {facts['max_drawdown']:.1%}"
    if facts["beta_vs_benchmark"] is not None:
        b = facts["beta_vs_benchmark"]
        risk += f", beta {b:.2f} ({'more' if b > 1 else 'less'} sensitive to the market than the benchmark)"
    out.append(risk + ".")

    losers = [p for p in facts["positions"] if p["unrealized_pct"] < -0.15]
    if losers:
        names = ", ".join(p["ticker"] for p in losers)
        out.append(f"**Review:** {names} {'is' if len(losers) == 1 else 'are'} down more than 15% from cost. Worth checking whether the original thesis still holds.")
    return [md_safe(line) for line in out]


def _api_key(secrets=None) -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        return secrets["ANTHROPIC_API_KEY"] if secrets is not None else None
    except Exception:
        return None


def claude_available(secrets=None) -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return _api_key(secrets) is not None


def claude_insights(facts: dict, secrets=None) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=_api_key(secrets))
    prompt = (
        "You are a portfolio analyst. Using ONLY the JSON facts below, write 4-6 short bullet "
        "points for an individual investor: performance vs benchmark, what drove it, "
        "concentration and risk, and one or two things worth reviewing. Cite the numbers you use. "
        "Do not invent data, do not predict prices, and do not tell them to buy or sell. "
        "End with one line noting this is not financial advice.\n\n"
        f"FACTS:\n{json.dumps(facts, indent=2, default=str)}"
    )
    msg = client.messages.create(model=MODEL, max_tokens=800, messages=[{"role": "user", "content": prompt}])
    return md_safe("".join(block.text for block in msg.content if getattr(block, "type", "") == "text"))
