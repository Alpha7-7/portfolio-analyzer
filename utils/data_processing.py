"""CSV validation and cleaning for stock transaction history."""

from __future__ import annotations

import io

import pandas as pd

REQUIRED_COLUMNS = ["ticker", "date", "transaction_type", "quantity", "price"]
SAMPLE_CSV = """ticker,date,transaction_type,quantity,price
AAPL,2023-01-10,Buy,10,145.00
MSFT,2023-02-15,Buy,5,250.00
AAPL,2023-06-20,Sell,3,180.00
NVDA,2023-09-01,Buy,4,470.00
"""


class ValidationError(ValueError):
    """Raised when an uploaded CSV can't be used. The message is shown to the user."""


def _row_list(idx) -> str:
    rows = [str(i + 2) for i in list(idx)[:8]]  # +2: header row + 1-based numbering
    more = "" if len(idx) <= 8 else f" (and {len(idx) - 8} more)"
    return ", ".join(rows) + more


def read_csv(file) -> pd.DataFrame:
    """Read an uploaded file (or path / buffer) into a DataFrame, with a clear error if it's empty or unreadable."""
    try:
        if hasattr(file, "getvalue"):
            data = file.getvalue()
            file = io.StringIO(data) if isinstance(data, str) else io.BytesIO(data)
        df = pd.read_csv(file, dtype=str, skipinitialspace=True)
    except pd.errors.EmptyDataError:
        raise ValidationError("The CSV file is empty.")
    except Exception as e:  # malformed file
        raise ValidationError(f"Could not read the file as CSV: {e}")
    if df.empty:
        raise ValidationError("The CSV has headers but no transaction rows.")
    return df


def validate_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and clean transactions.

    Returns (clean_df, warnings). Raises ValidationError listing every problem found.
    Clean columns: ticker (upper), date (datetime64), transaction_type ("Buy"/"Sell"),
    quantity (float > 0), price (float > 0), amount (quantity * price).
    """
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(
            f"Missing required column(s): {', '.join(missing)}. Expected headers: {','.join(REQUIRED_COLUMNS)}"
        )
    df = df[REQUIRED_COLUMNS].copy()
    df = df.dropna(how="all")
    if df.empty:
        raise ValidationError("The CSV has no transaction rows.")

    problems: list[str] = []

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    bad = df.index[df["ticker"].isin(["", "NAN", "NONE"])]
    if len(bad):
        problems.append(f"Missing ticker in row(s) {_row_list(bad)}.")

    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), errors="coerce")
    bad = df.index[df["date"].isna()]
    if len(bad):
        problems.append(f"Invalid date in row(s) {_row_list(bad)}.")

    tt = df["transaction_type"].astype(str).str.strip().str.lower()
    df["transaction_type"] = tt.map({"buy": "Buy", "sell": "Sell"})
    bad = df.index[df["transaction_type"].isna()]
    if len(bad):
        problems.append(f"transaction_type must be Buy or Sell; check row(s) {_row_list(bad)}.")

    for col in ("quantity", "price"):
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "").str.replace("$", "").str.strip(), errors="coerce")
        bad = df.index[df[col].isna() | (df[col] <= 0)]
        if len(bad):
            problems.append(f"{col} must be a positive number; check row(s) {_row_list(bad)}.")

    if problems:
        raise ValidationError(" ".join(problems))

    warnings = []
    dupes = df.duplicated(keep=False)
    if dupes.any():
        warnings.append(
            f"{int(df.duplicated().sum())} row(s) are exact duplicates of another row (rows {_row_list(df.index[dupes])}). "
            "They were kept, since two identical trades on one day are possible. Remove them from the CSV if they're mistakes."
        )

    df["amount"] = df["quantity"] * df["price"]
    # Chronological order; on the same day, process buys before sells.
    df["_order"] = df["transaction_type"].map({"Buy": 0, "Sell": 1})
    df = df.sort_values(["date", "_order"], kind="stable").drop(columns="_order").reset_index(drop=True)
    return df, warnings


def upload_stats(df: pd.DataFrame) -> dict:
    return {
        "transactions": len(df),
        "tickers": df["ticker"].nunique(),
        "first_date": df["date"].min(),
        "last_date": df["date"].max(),
        "buys": int((df["transaction_type"] == "Buy").sum()),
        "sells": int((df["transaction_type"] == "Sell").sum()),
    }
