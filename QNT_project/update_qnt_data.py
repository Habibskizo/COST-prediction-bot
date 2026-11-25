
"""
QNT/USD daily data updater
Paper-trading project — data collection only.

Install:
    pip install yfinance pandas numpy

Run:
    python update_qnt_data.py

Optional:
    python update_qnt_data.py --csv QNT_USD_1D_clean_New.csv
"""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


SYMBOL = "QNT-USD"
REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def utc_today():
    return datetime.now(timezone.utc).date()


def read_existing_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Existing dataset not found: {path.resolve()}"
        )

    df = pd.read_csv(path)

    # Normalize column names while accepting common alternatives.
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace("_", " ")

        if key in {"date", "datetime", "timestamp"}:
            rename[col] = "Date"
        elif key == "open":
            rename[col] = "Open"
        elif key == "high":
            rename[col] = "High"
        elif key == "low":
            rename[col] = "Low"
        elif key in {"close", "adj close", "adjusted close"}:
            # Prefer Close over Adj Close if both are present.
            if key == "close":
                rename[col] = "Close"
        elif key in {"volume", "vol"}:
            rename[col] = "Volume"

    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "The existing CSV is missing required columns: "
            f"{missing}. Found: {list(df.columns)}"
        )

    df = df[REQUIRED_COLUMNS].copy()
    df["Date"] = pd.to_datetime(
        df["Date"], errors="coerce", utc=True
    ).dt.strftime("%Y-%m-%d")

    for col in REQUIRED_COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def download_daily_data(start_date: str) -> pd.DataFrame:
    end_date = (utc_today() + timedelta(days=1)).isoformat()

    raw = yf.download(
        SYMBOL,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no daily candles.")

    # yfinance may return a MultiIndex column structure.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.reset_index()

    # Accept either Date or Datetime from yfinance.
    date_col = next(
        (c for c in raw.columns if str(c).lower() in {"date", "datetime"}),
        None,
    )
    if date_col is None:
        raise ValueError("Downloaded data has no Date/Datetime column.")

    raw = raw.rename(columns={date_col: "Date"})

    # Normalize provider column names.
    raw.columns = [str(c).strip().title() for c in raw.columns]

    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(
            f"Downloaded data is missing columns: {missing}"
        )

    raw = raw[required].copy()

    # Convert timestamps to UTC calendar dates.
    dates = pd.to_datetime(raw["Date"], errors="coerce", utc=True)
    raw["Date"] = dates.dt.strftime("%Y-%m-%d")

    for col in required[1:]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # Exclude today's candle: it may still be forming.
    today = utc_today().isoformat()
    raw = raw[raw["Date"] < today].copy()

    return raw


def validate_candles(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("No candles remain after data normalization.")

    if df["Date"].isna().any():
        raise ValueError("Dataset contains invalid dates.")

    if df["Date"].duplicated().any():
        raise ValueError("Dataset contains duplicate dates.")

    numeric = ["Open", "High", "Low", "Close", "Volume"]

    if df[numeric].isna().any().any():
        bad = df[numeric].isna().sum()
        raise ValueError(f"Missing numeric candle values:\n{bad}")

    values = df[numeric].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Dataset contains infinite numeric values.")

    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Prices must all be positive.")

    if (df["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")

    invalid_high = (
        (df["High"] < df["Open"])
        | (df["High"] < df["Close"])
        | (df["High"] < df["Low"])
    )

    invalid_low = (
        (df["Low"] > df["Open"])
        | (df["Low"] > df["Close"])
    )

    if invalid_high.any() or invalid_low.any():
        raise ValueError("One or more OHLC candles are inconsistent.")

    latest = pd.to_datetime(df["Date"]).max().date()
    expected_latest = utc_today() - timedelta(days=1)

    if latest < expected_latest:
        raise RuntimeError(
            "Latest finalized candle is stale. "
            f"Expected at least {expected_latest}, received {latest}. "
            "No file was changed."
        )


def atomic_save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            prefix="qnt_update_",
            dir=path.parent,
            delete=False,
            newline="",
            encoding="utf-8",
        ) as tmp:
            temp_name = tmp.name
            df.to_csv(tmp, index=False)

        os.replace(temp_name, path)

    finally:
        if temp_name and os.path.exists(temp_name):
            os.remove(temp_name)


def update_dataset(csv_path: Path) -> pd.DataFrame:
    existing = read_existing_csv(csv_path)

    last_date = pd.to_datetime(existing["Date"]).max().date()
    download_start = (last_date - timedelta(days=7)).isoformat()

    print(f"Existing rows: {len(existing):,}")
    print(f"Last stored candle: {last_date}")
    print(f"Downloading {SYMBOL} from {download_start}...")

    fresh = download_daily_data(download_start)

    if fresh.empty:
        raise RuntimeError("No finalized new candles were downloaded.")

    combined = pd.concat(
        [existing, fresh],
        ignore_index=True,
    )

    combined["Date"] = pd.to_datetime(
        combined["Date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    # New provider values replace overlapping old rows.
    combined = (
        combined
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    combined = combined[REQUIRED_COLUMNS]
    validate_candles(combined)

    new_rows = len(combined) - len(existing)
    latest_date = combined["Date"].iloc[-1]

    atomic_save(combined, csv_path)

    print("\nQNT dataset updated successfully.")
    print(f"Rows now: {len(combined):,}")
    print(f"New net rows: {new_rows:,}")
    print(f"Latest finalized candle: {latest_date}")
    print(f"Saved to: {csv_path.resolve()}")

    return combined


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="QNT_USD_1D_clean_New.csv",
        help="Path to the existing QNT/USD CSV dataset.",
    )
    args = parser.parse_args()

    update_dataset(Path(args.csv))


if __name__ == "__main__":
    main()
