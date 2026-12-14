# Build log

How this app was built with an AI coding assistant, and what changed between iterations. Useful raw material for the Week 1 write-up.

## Starting prompt

> "Build Path A" — a Stock Portfolio Analyzer in Streamlit from CSV data, per the Week 1 handout.

The handout's sample CSV link and step-by-step prompts were still placeholders, so the assistant generated its own sample dataset and designed the app around a holdings file plus a price-history file.

## Design decisions

1. **Split analytics from UI.** All maths lives in `analytics.py` (plain pandas), so it can be unit-tested without Streamlit. `app.py` only handles layout and charts.
2. **Simulated sample data, clearly labeled.** The sandbox couldn't reach market-data APIs, so prices are generated with a seeded script. The sidebar and README both say they're simulated. Live mode (yfinance) gives real prices.
3. **Time-weighted returns.** A naive "value today / value at start" treats buying a new stock as a gain. The app treats each purchase as a deposit. There's a unit test proving a flat-price portfolio with a mid-period purchase shows 0% return.
4. **Grounded AI insights.** Claude only sees a small JSON of numbers computed by the app, and the app shows that JSON. Without an API key, rule-based insights fill in, so the demo never breaks.

## Iterations and bugs fixed

| # | What I saw | Fix |
|---|---|---|
| 1 | Streamlit's default red accent clashed with the blue/red gain-loss colours | Added `.streamlit/config.toml` with a blue primary colour |
| 2 | `use_container_width` is deprecated in current Streamlit | Switched to `width="stretch"` |
| 3 | Bar labels cut off at the right edge (NVDA "$8,92…", "24.6…") and the largest loss label collided with the y-axis | Added `bar_range()` to pad axes on both sides for outside labels |
| 4 | Risk-vs-return labels overlapped (KO/JNJ, XOM/GOOGL) | First tried side labels, which made JPM's label look like it belonged to MSFT. Final rule: label above each point, except the lower point of a close pair, which labels below. Also padded axes so NVDA's label isn't clipped |
| 5 | Insights text rendered as maths: "$8,922; GOOGL cost the most $" became italic LaTeX | Escaped `$` before rendering markdown (`md_safe()`), plus a test |
| 6 | Screenshots only captured the first screen because Streamlit scrolls inside its own container | Took screenshots with a taller browser window |

## Testing

- 15 tests: metric maths against hand calculations, CSV validation messages, wide vs long price formats, yfinance frame conversion, a mocked Claude call, and headless runs of the real app with different filters (including an empty selection).
- Every tab was rendered in a headless browser and checked visually after each fix.
