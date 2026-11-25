"""Download COST and ^GSPC daily bars (yfinance, auto_adjust=True), validate, snapshot with sha256.

Writes cost_project/data/COST_1D.csv and SPX_1D.csv (refuses to overwrite) plus hashed copies in
data_snapshots/. Stops on any integrity problem - nothing is imputed.
"""
import hashlib
import json
import os
import sys

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
SNAP = os.path.join(ROOT, "data_snapshots")
START, END_EXCL = "1986-01-01", "2026-11-21"   # last complete session = 2026-11-20 (Fri)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def fetch(ticker):
    raw = yf.download(ticker, start=START, end=END_EXCL, interval="1d", auto_adjust=True,
                      progress=False, threads=False)
    if raw is None or raw.empty:
        raise SystemExit(f"{ticker}: download failed - stop (no data invented)")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    return df.sort_index()


def check(name, df, need_volume=True):
    problems = {}
    if df.index.has_duplicates: problems["duplicate_dates"] = int(df.index.duplicated().sum())
    if df.isna().any().any(): problems["nan_rows"] = int(df.isna().any(axis=1).sum())
    px = df[["Open", "High", "Low", "Close"]]
    if (px <= 0).any().any(): problems["non_positive_rows"] = int((px <= 0).any(axis=1).sum())
    bad = (df.High < px.max(axis=1) - 1e-9) | (df.Low > px.min(axis=1) + 1e-9)
    if bad.any(): problems["ohlc_inconsistent_rows"] = int(bad.sum())
    if need_volume and (df.Volume <= 0).any(): problems["zero_volume_rows"] = int((df.Volume <= 0).sum())
    gaps = df.index.to_series().diff().dt.days
    info = {"rows": len(df), "start": str(df.index.min().date()), "end": str(df.index.max().date()),
            "max_gap_days": int(gaps.max()), "gaps_over_5d": [str(x.date()) for x in gaps[gaps > 5].index],
            "abs_ret_over_15%": [str(x.date()) for x in df.Close.pct_change().abs().loc[lambda s: s > 0.15].index]}
    return problems, info


def main():
    os.makedirs(DATA, exist_ok=True); os.makedirs(SNAP, exist_ok=True)
    report = {"yfinance": yf.__version__, "auto_adjust": True, "start": START, "end_exclusive": END_EXCL}
    for ticker, fname, vol in (("COST", "COST_1D.csv", True), ("^GSPC", "SPX_1D.csv", False)):
        out = os.path.join(DATA, fname)
        if os.path.exists(out):
            raise SystemExit(f"{out} exists; refusing to overwrite")
        df = fetch(ticker)
        problems, info = check(ticker, df, need_volume=vol)
        if problems:
            print(json.dumps({ticker: {"problems": problems, **info}}, indent=1))
            raise SystemExit(f"{ticker}: integrity problems - stop and report, nothing saved")
        df.to_csv(out)
        h = sha(out)
        snap = os.path.join(SNAP, f"{fname[:-4]}_{info['end']}_{h[:12]}.csv")
        df.to_csv(snap)
        report[ticker] = {**info, "sha256": h, "file": os.path.relpath(out, ROOT), "snapshot": os.path.relpath(snap, ROOT)}
    cost, spx = pd.read_csv(os.path.join(DATA, "COST_1D.csv"), index_col=0, parse_dates=True), \
        pd.read_csv(os.path.join(DATA, "SPX_1D.csv"), index_col=0, parse_dates=True)
    report["cost_dates_missing_in_spx"] = int(len(cost.index.difference(spx.index)))
    with open(os.path.join(DATA, "data_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
