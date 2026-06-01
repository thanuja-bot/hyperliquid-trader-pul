"""
Data loading and preprocessing pipeline for the Hyperliquid dashboard.
Handles timestamp conversion, symbol normalisation, flexible column aliasing,
and memory-efficient dataset merging.
"""

import io
import pandas as pd
import numpy as np


# ── Symbol normalisation map ──────────────────────────────────────────────────
# Raw API spot identifiers → human-readable names.
# '@107' is the raw spot ID for HYPE. Normalise BEFORE any aggregation.
SYMBOL_MAP: dict[str, str] = {
    "@107": "HYPE",
    "@1":   "PURR/USDC",
    "@4":   "UBTC",
    "@5":   "UETH",
    # Extend as new raw IDs are discovered in the data.
}


def _normalise_symbols(df: pd.DataFrame) -> pd.DataFrame:
    df["symbol"] = df["symbol"].replace(SYMBOL_MAP)
    return df


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _infer_date_column(df: pd.DataFrame) -> str:
    for candidate in ["time","timestamp","Time","Timestamp","date","Date","DATE"]:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"No recognisable date/time column found. Available: {list(df.columns)}")


def load_trader_data(source) -> pd.DataFrame:
    """
    Load and clean the Hyperliquid historical trader fill dataset.

    Accepts bytes (from st.file_uploader) or a file path string.
    Returns a DataFrame with a standardised 'Date' column (datetime64[ns]).
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)

    df = pd.read_csv(source, low_memory=False)
    df.columns = df.columns.str.strip()

    # ── Flexible column aliasing ──────────────────────────────────────────────
    rename_map = {
        "px":         "execution_price",
        "price":      "execution_price",
        "sz":         "size",
        "closedPnl":  "closedPnl",
        "closedPNL":  "closedPnl",
        "closed_pnl": "closedPnl",
        "pnl":        "closedPnl",
        "dir":        "side",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    # Ensure closedPnl exists
    if "closedPnl" not in df.columns:
        df["closedPnl"] = 0.0

    # ── Timestamp → YYYY-MM-DD ────────────────────────────────────────────────
    time_col = _infer_date_column(df)
    if time_col in ("time", "timestamp", "Time", "Timestamp"):
        raw = pd.to_numeric(df[time_col], errors="coerce")
        is_ms = raw > 1e10          # millisecond vs second detection
        df["Date"] = pd.to_datetime(
            raw.where(is_ms, raw * 1000), unit="ms", utc=True, errors="coerce"
        ).dt.tz_localize(None).dt.normalize()
    else:
        df["Date"] = pd.to_datetime(df[time_col], errors="coerce").dt.normalize()

    # ── Numeric coercion ──────────────────────────────────────────────────────
    df = _coerce_numeric(df, ["closedPnl","size","execution_price","leverage"])

    # ── Symbol normalisation (must happen BEFORE any groupby) ─────────────────
    if "symbol" not in df.columns:
        raise ValueError("Trader data must contain a 'symbol' column.")
    df = _normalise_symbols(df)

    # ── Derived columns ───────────────────────────────────────────────────────
    if "size" in df.columns and "execution_price" in df.columns:
        df["notional"] = df["size"].abs() * df["execution_price"].abs()

    # Normalise side values
    if "side" in df.columns:
        df["side"] = (
            df["side"].astype(str).str.strip().str.title()
            .replace({"B": "Buy", "S": "Sell", "Long": "Buy", "Short": "Sell"})
        )

    df = df.dropna(subset=["Date"])
    df["closedPnl"] = df["closedPnl"].fillna(0.0)
    return df


def load_sentiment_data(source) -> pd.DataFrame:
    """
    Load and clean the Bitcoin Fear/Greed Index dataset.
    Returns a DataFrame with 'Date' (datetime64[ns]) and 'Classification' columns.
    """
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)

    df = pd.read_csv(source, low_memory=False)
    df.columns = df.columns.str.strip()

    for alias in ["date","Date","DATE","timestamp","Timestamp"]:
        if alias in df.columns and alias != "Date":
            df.rename(columns={alias: "Date"}, inplace=True)
            break

    if "Date" not in df.columns:
        raise ValueError("Sentiment data must contain a 'Date' column.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["Date"])

    for alias in ["classification","Classification","sentiment","Sentiment","value_classification"]:
        if alias in df.columns and alias != "Classification":
            df.rename(columns={alias: "Classification"}, inplace=True)
            break

    if "Classification" not in df.columns:
        raise ValueError("Sentiment data must contain a 'Classification' column.")

    df["Classification"] = df["Classification"].astype(str).str.strip().str.title()

    # Include numeric sentiment value if available
    for val_col in ["value","Value","score","Score","index","Index"]:
        if val_col in df.columns:
            df.rename(columns={val_col: "sentiment_value"}, inplace=True)
            df["sentiment_value"] = pd.to_numeric(df["sentiment_value"], errors="coerce")
            break

    return df.drop_duplicates("Date")


def merge_datasets(trader: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    """
    Left-merge trader fills with the sentiment index on 'Date'.
    Rows with no matching sentiment day are kept (Classification = 'Unknown').
    """
    cols = ["Date","Classification"]
    if "sentiment_value" in sentiment.columns:
        cols.append("sentiment_value")
    merged = trader.merge(sentiment[cols], on="Date", how="left")
    merged["Classification"] = merged["Classification"].fillna("Unknown")
    return merged
