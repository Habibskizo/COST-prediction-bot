"""Append-only hash-linked ledger for the trend-regime model's daily paper decisions.
Reads the outputs written by QNT_Trend_Regime_Model.ipynb; aborts if a replay disagrees with a recorded block."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qnt_core as q  # noqa: E402

LEDGER = os.path.join(ROOT, "paper_ledger_trend_regime_20260930.json")
PRED = os.path.join(ROOT, "audit_results", "trend_regime_test_predictions.csv")
EQ = os.path.join(ROOT, "audit_results", "trend_regime_test_equity.csv")
CLEAN_FROM = pd.Timestamp("2026-11-22")


def main():
    p = pd.read_csv(PRED, index_col=0, parse_dates=True)
    eq = pd.read_csv(EQ, index_col=0, parse_dates=True)["MODEL strategy"]
    chain = q.ledger_load(LEDGER)
    seen = {b["data"]["decision_date"]: b["data"] for b in chain}
    data_hash = q.file_sha256(os.path.join(ROOT, "QNT_USD_1D_clean_New.csv"))
    added = 0
    for t, r in p.iterrows():
        fill = t + pd.Timedelta(days=1)
        if fill not in eq.index:
            continue                                   # pending: no next session yet
        rec = {"decision_date": str(t.date()), "fill_date": str(fill.date()), "model": "trend-regime LR (H=5)",
               "p_up": round(float(r.p_up), 6), "target_weight": round(float(r.weight), 6),
               "equity_close": round(float(eq[fill]), 2)}
        old = seen.get(rec["decision_date"])
        if old is not None:
            if (old["p_up"], old["target_weight"], old["equity_close"]) != (rec["p_up"], rec["target_weight"], rec["equity_close"]):
                raise SystemExit(f"Trend ledger mismatch on {rec['decision_date']}: {old} vs {rec}")
            continue
        q.ledger_append(chain, {**rec, "data_sha256": data_hash, "designed_blind": bool(t >= CLEAN_FROM),
                                "recorded_utc": pd.Timestamp.now(tz="UTC").isoformat()})
        added += 1
    if added:
        q.ledger_save_atomic(chain, LEDGER)
    print(f"trend ledger: {len(chain)} blocks, {added} added, valid={q.ledger_valid(chain)[0]}")


if __name__ == "__main__":
    main()
