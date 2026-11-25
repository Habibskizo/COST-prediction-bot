"""Stage 1+2 of the pre-registered Oct-Nov protocol (see AUDIT_NOTES.md section 4c).

1. Re-run the notebook's 16-trial grid on the 2022-2023 validation window with purged splits.
2. Train the frozen 5-seed ensemble on labels whose outcome < 2026-09-30 and save a NEW bundle.
Refuses to overwrite an existing bundle directory.
"""
import itertools
import json
import os
import random
import sys
import time
from importlib import metadata as md

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qnt_core as q  # noqa: E402

CSV = os.path.join(ROOT, "QNT_USD_1D_clean_New.csv")
BUNDLE = os.path.join(ROOT, "paper_bundle_frozen_20260930")
OUT = os.path.join(ROOT, "audit_results")
SEED, THETA_MULT = 42, 0.5
VAL_START, VAL_END_EXCL = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-01-01")
B = pd.Timestamp("2026-09-30")
FEATS = q.ALL_FEATURES


def fit_ensemble(Xw, y, fit, va, seeds, cfg, epochs=100):
    from sklearn.preprocessing import RobustScaler
    from tensorflow import keras
    from tensorflow.keras import callbacks
    sc = RobustScaler().fit(Xw[fit])
    Xtr, Xva = sc.transform(Xw[fit]), sc.transform(Xw[va])
    cw = q.class_weights(y[fit])
    models, epochs_run = [], []
    for s in seeds:
        keras.backend.clear_session(); keras.utils.set_random_seed(s)
        m = q.build_model(Xtr.shape[1], **cfg)
        h = m.fit(Xtr, y[fit], validation_data=(Xva, y[va]), epochs=epochs, batch_size=64, class_weight=cw,
                  verbose=0, callbacks=[callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
        models.append(m); epochs_run.append(len(h.history["loss"]))
    return sc, models, epochs_run


def main():
    from sklearn.metrics import balanced_accuracy_score, f1_score
    if os.path.exists(BUNDLE):
        raise SystemExit(f"{BUNDLE} already exists; refusing to overwrite (move it away deliberately).")
    os.makedirs(OUT, exist_ok=True)
    df = q.load_qnt_csv(CSV)
    d = q.add_labels(q.build_features(df), 1)
    print("data", df.index.min().date(), "->", df.index.max().date(), "| feature rows", len(d))

    # ---------------- stage 1: validation-only config search (purged)
    GRID = list(itertools.product([3, 5, 10, 20], [0.2, 0.3, 0.5], [1e-4, 1e-3, 1e-2], [1e-3, 3e-4]))
    random.Random(0).shuffle(GRID); GRID = GRID[:16]
    rows, t0 = [], time.time()
    for lb, dr, l2, lr in GRID:
        Xw, idx, fwd, out = q.windowed(d, FEATS, lb)
        tr = q.eligible_before(idx, fwd, out, VAL_START)
        theta = q.theta_from(fwd, tr, THETA_MULT); y = q.labels_from(fwd, theta)
        fit, iva = q.purged_inner_split(tr, idx, out)
        va = np.where((idx >= VAL_START) & np.isfinite(fwd) & (out < VAL_END_EXCL))[0]
        sc, models, ep = fit_ensemble(Xw, y, fit, iva, [SEED + s for s in range(3)], dict(dropout=dr, l2=l2, lr=lr))
        ba, mf = [], []
        for m in models:
            pr = m.predict(sc.transform(Xw[va]), verbose=0).argmax(1)
            ba.append(balanced_accuracy_score(y[va], pr)); mf.append(f1_score(y[va], pr, average="macro"))
        rows.append({"lookback": lb, "dropout": dr, "l2": l2, "lr": lr, "val_balanced_acc": np.mean(ba),
                     "val_balanced_acc_sd": np.std(ba), "val_macro_f1": np.mean(mf), "mean_epochs": np.mean(ep),
                     "n_train": len(fit), "n_val": len(va), "theta": theta})
        print(f"lb={lb} dr={dr} l2={l2} lr={lr} -> bal_acc {np.mean(ba):.3f} (+/-{np.std(ba):.3f})  [{time.time()-t0:.0f}s]", flush=True)
    search = pd.DataFrame(rows).sort_values("val_balanced_acc", ascending=False).reset_index(drop=True)
    search.to_csv(os.path.join(OUT, "validation_search_purged.csv"), index=False)
    best = search.iloc[0]
    cfg = dict(dropout=float(best.dropout), l2=float(best.l2), lr=float(best.lr)); LB = int(best.lookback)
    print("FROZEN CONFIG:", cfg, "lookback", LB)

    # ---------------- stage 2: frozen model, all labels with outcome < B
    Xw, idx, fwd, out = q.windowed(d, FEATS, LB)
    tr = q.eligible_before(idx, fwd, out, B)
    theta = q.theta_from(fwd, tr, THETA_MULT); y = q.labels_from(fwd, theta)
    fit, iva = q.purged_inner_split(tr, idx, out)
    atr_extreme = float(d.loc[d.index < B, "atr_pct"].quantile(0.95))
    seeds = [SEED + s for s in range(5)]
    sc, models, ep = fit_ensemble(Xw, y, fit, iva, seeds, cfg)
    os.makedirs(BUNDLE)
    import joblib
    for i, m in enumerate(models, 1):
        m.save(os.path.join(BUNDLE, f"model_{i}.keras"))
    joblib.dump(sc, os.path.join(BUNDLE, "scaler.joblib"))
    pk = {}
    for p in ["numpy", "pandas", "scikit-learn", "tensorflow", "scipy", "joblib"]:
        try: pk[p] = md.version(p)
        except md.PackageNotFoundError: pk[p] = None
    meta = {"model_version": "qnt-mlp-audited-frozen-20260930", "features": FEATS, "lookback": LB,
            "model_cfg": cfg, "epochs_max": 100, "patience": 10, "batch_size": 64, "seeds": seeds,
            "epochs_run": ep, "theta_mult": THETA_MULT, "theta": theta, "atr_extreme": atr_extreme,
            "horizon": 1, "class_order": q.CLASSES, "boundary_first_test_decision": str(B.date()),
            "train_first_decision": str(idx[tr[0]].date()), "train_last_decision": str(idx[tr[-1]].date()),
            "train_last_outcome": str(out[tr[-1]].date()), "inner_fit_rows": int(len(fit)),
            "inner_val_rows": int(len(iva)), "inner_val_start": str(idx[iva[0]].date()),
            "train_class_share": np.bincount(y[tr], minlength=3).tolist(),
            "data_file": os.path.basename(CSV), "data_sha256": q.file_sha256(CSV),
            "data_last_date": str(df.index.max().date()), "python": sys.version.split()[0], "packages": pk,
            "created_utc": pd.Timestamp.utcnow().isoformat(),
            "selection": "16-trial grid, purged, validation 2022-01-01..2023-12-31 balanced accuracy (3 seeds)"}
    with open(os.path.join(BUNDLE, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: meta[k] for k in ["lookback", "model_cfg", "theta", "atr_extreme", "train_last_outcome",
                                           "epochs_run", "train_class_share"]}, indent=1))
    print("Saved", BUNDLE)


if __name__ == "__main__":
    main()
