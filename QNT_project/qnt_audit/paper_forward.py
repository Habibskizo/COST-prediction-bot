"""PAPER-ONLY evaluation of the frozen model, 2026-10-01 -> 2026-11-30 (pre-registered, AUDIT_NOTES 4c).

No exchange, wallet or order connection. Each run:
  1. (optional --update) snapshots the CSV, then runs update_qnt_data.py to add finalized candles;
  2. loads the frozen bundle (never retrains);
  3. replays the whole test window deterministically and appends any NEW filled days to a
     dedicated hash-linked ledger (append-only; a mismatch with an earlier record aborts);
  4. writes audit_results/oct_nov_report.md plus CSVs.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qnt_core as q  # noqa: E402

CSV = os.path.join(ROOT, "QNT_USD_1D_clean_New.csv")
BUNDLE = os.path.join(ROOT, "paper_bundle_frozen_20260930")
OUT = os.path.join(ROOT, "audit_results")
LEDGER = os.path.join(ROOT, "paper_ledger_frozen_20260930.json")
SNAPS = os.path.join(ROOT, "data_snapshots")
LAST_DECISION = pd.Timestamp("2026-11-29")      # fills at the 30 Nov open; valued at the 30 Nov close
SEALED_FROM = pd.Timestamp("2026-11-19")        # decisions from here were never seen before the freeze


def update_data():
    os.makedirs(SNAPS, exist_ok=True)
    h = q.file_sha256(CSV)[:12]
    snap = os.path.join(SNAPS, f"QNT_USD_1D_{pd.Timestamp.utcnow():%Y%m%dT%H%M%SZ}_{h}.csv")
    shutil.copy2(CSV, snap)
    print("Snapshot:", os.path.basename(snap))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "update_qnt_data.py"), "--csv", CSV],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip()[-600:])
    if r.returncode != 0:
        raise SystemExit("Updater failed:\n" + r.stderr[-2000:])


def load_bundle():
    import joblib
    from tensorflow import keras
    with open(os.path.join(BUNDLE, "metadata.json")) as f:
        meta = json.load(f)
    models = [keras.models.load_model(os.path.join(BUNDLE, f"model_{i}.keras")) for i in range(1, len(meta["seeds"]) + 1)]
    return meta, joblib.load(os.path.join(BUNDLE, "scaler.joblib")), models


def class_metrics(o):
    from scipy.stats import binomtest
    from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
    y = o.y.values.astype(int); P = o[["p_sell", "p_hold", "p_buy"]].values; pr = P.argmax(1)
    rep = classification_report(y, pr, labels=[0, 1, 2], output_dict=True, zero_division=0)
    sig = pr != 1; hit = np.sign(o.fwd_ret.values[sig]) == np.where(pr[sig] == 2, 1, -1)
    ci = binomtest(int(hit.sum()), int(sig.sum()), 0.5).proportion_ci() if sig.any() else None
    share = np.bincount(y, minlength=3) / len(y)
    prior = np.tile(share, (len(y), 1))
    return {"n": len(o), "from": str(o.index.min().date()), "to": str(o.index.max().date()),
            "class_share_SELL/HOLD/BUY": np.round(share, 3).tolist(), "majority_acc": float(share.max()),
            "accuracy": float((pr == y).mean()), "balanced_acc": float(balanced_accuracy_score(y, pr)),
            "macro_f1": float(f1_score(y, pr, average="macro", labels=[0, 1, 2], zero_division=0)),
            **{f"{c}_precision": rep[str(i)]["precision"] for i, c in enumerate(q.CLASSES)},
            **{f"{c}_recall": rep[str(i)]["recall"] for i, c in enumerate(q.CLASSES)},
            "log_loss": float(log_loss(y, np.clip(P, 1e-7, 1), labels=[0, 1, 2])),
            "log_loss_in_window_prior(optimistic ref)": float(log_loss(y, np.clip(prior, 1e-7, 1), labels=[0, 1, 2])),
            "n_signals": int(sig.sum()), "directional_acc": float(hit.mean()) if sig.any() else np.nan,
            "dir_acc_95ci": [round(ci.low, 3), round(ci.high, 3)] if ci else None,
            "confusion(rows=true S/H/B)": confusion_matrix(y, pr, labels=[0, 1, 2]).tolist()}


def sync_ledger(log, data_hash):
    chain = q.ledger_load(LEDGER)
    by_date = {b["data"]["decision_date"]: b for b in chain}
    added = 0
    for _, r in log.iterrows():
        rec = {"decision_date": str(r.decision_date.date()), "fill_date": str(r.fill_date.date()),
               "mode": "FULL", "signal": r.signal, "executed": r.executed,
               "p": [round(r.p_sell, 6), round(r.p_hold, 6), round(r.p_buy, 6)],
               "qty": round(float(r.qty), 8), "price": round(float(r.price), 8), "equity_close": round(float(r.equity), 2)}
        old = by_date.get(rec["decision_date"])
        if old is not None:
            o = old["data"]
            if (o["signal"], o["executed"], o["qty"], o["price"]) != (rec["signal"], rec["executed"], rec["qty"], rec["price"]):
                raise SystemExit(f"Ledger mismatch on {rec['decision_date']}: recorded {o} vs replay {rec}. "
                                 "Data was probably revised by the provider; investigate before continuing.")
            continue
        q.ledger_append(chain, {**rec, "data_sha256": data_hash, "recorded_utc": pd.Timestamp.utcnow().isoformat(),
                                "sealed_forward": bool(r.decision_date >= SEALED_FROM)})
        added += 1
    if added:
        q.ledger_save_atomic(chain, LEDGER)
    return len(chain), added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="snapshot CSV then fetch finalized candles")
    ap.add_argument("--shuffles", type=int, default=200)
    a = ap.parse_args()
    if a.update:
        update_data()
    os.makedirs(OUT, exist_ok=True)
    meta, sc, models = load_bundle()
    B, LB, feats = pd.Timestamp(meta["boundary_first_test_decision"]), meta["lookback"], meta["features"]
    df = q.load_qnt_csv(CSV)
    data_hash = q.file_sha256(CSV)
    d = q.add_labels(q.build_features(df), 1)
    Xw, idx, fwd, out = q.windowed(d, feats, LB)
    te = np.where((idx >= B) & (idx <= LAST_DECISION))[0]
    X = sc.transform(Xw[te])
    P = np.mean([m.predict(X, verbose=0) for m in models], axis=0)
    preds = pd.DataFrame(P, index=idx[te], columns=["p_sell", "p_hold", "p_buy"])
    preds["fwd_ret"] = fwd[te]; preds["y"] = q.labels_from(fwd[te], meta["theta"])
    labelled = preds[np.isfinite(preds.fwd_ret)]

    eqs, logs, sums = {}, {}, {}
    for mode in ["FULL", "NN", "AMD"]:
        eqs[mode], logs[mode], sums[mode] = q.simulate(preds, d, meta["atr_extreme"], mode=mode)
    E = eqs["FULL"]
    eqs["Buy&Hold"] = q.buy_hold(E.index, d)
    eqs["Always HOLD"] = pd.Series(1_000_000.0, index=E.index)
    perf = pd.DataFrame({k: q.equity_metrics(v) for k, v in eqs.items()}).T
    for k in ["FULL", "NN", "AMD"]:
        for c in ["executions", "closed_trades", "win_rate_%", "fees_usd", "slippage_usd", "turnover_usd", "liquidation_value", "open_units"]:
            perf.loc[k, c] = sums[k][c]

    rng = np.random.default_rng(0); Pv = preds[["p_sell", "p_hold", "p_buy"]].values; sims = []
    for _ in range(a.shuffles):
        sh = preds.copy(); sh[["p_sell", "p_hold", "p_buy"]] = Pv[rng.permutation(len(Pv))]
        sims.append(q.equity_metrics(q.simulate(sh, d, meta["atr_extreme"], mode="FULL")[0])["return_%"])
    sims = np.array(sims); real = perf.loc["FULL", "return_%"]
    costs = {f"fee {f:.2%}/slip {s:.2%}": q.equity_metrics(q.simulate(preds, d, meta["atr_extreme"], "FULL", fee=f, slippage=s)[0])["return_%"]
             for f, s in [(0.0005, 0.0005), (0.001, 0.0005), (0.003, 0.001), (0.005, 0.002)]}

    cm_all = class_metrics(labelled)
    seen, sealed = labelled[labelled.index < SEALED_FROM], labelled[labelled.index >= SEALED_FROM]
    cm_seen = class_metrics(seen)
    cm_sealed = class_metrics(sealed) if len(sealed) >= 1 else None
    n_chain, added = sync_ledger(logs["FULL"], data_hash)

    logs["FULL"].to_csv(os.path.join(OUT, "oct_nov_FULL_daily_log.csv"), index=False)
    pd.DataFrame(eqs).to_csv(os.path.join(OUT, "oct_nov_equity_curves.csv"))
    preds.to_csv(os.path.join(OUT, "oct_nov_predictions.csv"))
    pending = preds.index[-1] if preds.index[-1] >= d.index[-1] else None
    last_eq_date = E.index[-1]
    complete = last_eq_date >= pd.Timestamp("2026-11-30")

    def fmt(x):
        return json.dumps(x, indent=1, default=float)
    L = []
    L.append("# QNT/USD frozen-model paper test, 2026-10-01 to 2026-11-30\n")
    L.append(f"**Status:** {'COMPLETE' if complete else 'IN PROGRESS'}. Data to {df.index.max().date()} (sha256 {data_hash[:16]}…). "
             f"Portfolio valued at the close of {last_eq_date.date()}.\n")
    L.append("**This is a hypothetical paper simulation, not live trading and not evidence of profitability.**\n")
    L.append("## Protocol (pre-registered, AUDIT_NOTES §4c)")
    L.append(f"- Model: MLP (`build_model`), {len(feats)} features, lookback {LB}, config {meta['model_cfg']} chosen on 2022–2023 validation only.")
    L.append(f"- Trained once on labels with outcome ≤ {meta['train_last_outcome']} (strictly before {B.date()}). No retraining during the test.")
    L.append(f"- theta = {meta['theta']:.4f} (0.5×σ of training next-day returns); ATR_EXTREME = {meta['atr_extreme']:.4f} (training rows only).")
    L.append("- USD 1,000,000; fee 0.10% + slippage 0.05% per side; decision at close t, fill at open t+1; ATR stop; 2% risk sizing; long/cash only.")
    L.append(f"- Decisions {B.date()} → {min(LAST_DECISION, preds.index[-1]).date()}: dates before {SEALED_FROM.date()} were **already viewed** in earlier notebook runs; "
             f"dates from {SEALED_FROM.date()} are the **sealed forward test**.\n")
    L.append("## Portfolio (headline = FULL)")
    show = perf[["start", "end", "final_usd", "return_%", "max_dd_%", "sharpe_ann365", "executions", "closed_trades",
                 "fees_usd", "slippage_usd", "turnover_usd", "liquidation_value"]].copy()
    L.append(show.to_markdown(floatfmt=".2f"))
    L.append(f"\nFULL final value: **USD {perf.loc['FULL','final_usd']:,.2f}** ({real:+.2f}%), liquidation value USD {perf.loc['FULL','liquidation_value']:,.2f}. "
             f"Buy & hold: USD {perf.loc['Buy&Hold','final_usd']:,.2f} ({perf.loc['Buy&Hold','return_%']:+.2f}%).")
    L.append(f"Sharpe is annualised with √365 over a short window and is not meaningful at this sample size.\n")
    L.append(f"**Shuffled-probability benchmark** ({a.shuffles} permutations, FULL rules): median {np.median(sims):+.2f}%, "
             f"5–95% [{np.percentile(sims,5):+.2f}%, {np.percentile(sims,95):+.2f}%]; real beats {np.mean(sims < real):.0%}.\n")
    L.append("**Cost sensitivity (FULL return %):** " + ", ".join(f"{k}: {v:+.2f}%" for k, v in costs.items()) + "\n")
    L.append("## Classification (1-day SELL/HOLD/BUY target)")
    L.append("All labelled test decisions:\n```\n" + fmt(cm_all) + "\n```")
    L.append("Previously viewed part only:\n```\n" + fmt(cm_seen) + "\n```")
    L.append("Sealed forward part:\n```\n" + (fmt(cm_sealed) if cm_sealed else "no labelled sealed decisions yet") + "\n```")
    L.append(f"\n## Ledger\n`{os.path.basename(LEDGER)}`: {n_chain} blocks, {added} added this run, chain valid. "
             f"Pending decision without a fill yet: {pending.date() if pending is not None else 'none'}.")
    with open(os.path.join(OUT, "oct_nov_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:3]))
    print(show.to_string())
    print(f"shuffle median {np.median(sims):+.2f}% | real beats {np.mean(sims < real):.0%}")
    print("ledger blocks", n_chain, "added", added)


if __name__ == "__main__":
    main()
