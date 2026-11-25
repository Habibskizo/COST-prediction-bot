"""COST (Costco) research pipeline - pre-registered in AUDIT_NOTES.md section 6a.

Stages (run in order; each refuses to overwrite its outputs):
  python cost_pipeline.py search    validation-only selection (data < 2016) -> frozen/config_A.json, config_B.json
  python cost_pipeline.py confirm   yearly refits 2016-2020, report only
  python cost_pipeline.py holdout   yearly refits 2021-.. ; runs ONCE (frozen/HOLDOUT_LOCK.json)

Track A = the audited QNT MLP + agents/judge (qnt_core, unchanged).
Track B = the trend-regime classifier (LR/HGB/RF) with ^GSPC context instead of BTC.
"""
import itertools
import json
import os
import random
import sys
import time
import warnings
from importlib import metadata as md

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)                       # qnt_core.py (agents, judge, simulator) - byte-identical copy of the QNT audit module
import qnt_core as q  # noqa: E402

warnings.filterwarnings("ignore")
DATA, FROZEN, RES = (os.path.join(HERE, x) for x in ("data", "frozen", "results"))
SEED, THETA_MULT, ANN = 42, 0.5, 252
TRAIN_END = pd.Timestamp("2012-01-01")             # selection training: outcome < this
VAL_START, VAL_END_EXCL = TRAIN_END, pd.Timestamp("2016-01-01")
CONF_YEARS, HOLD_FIRST = range(2016, 2021), 2021
INITIAL, FEE, SLIP = 1_000_000.0, 0.001, 0.0005
VOL_TARGET, BAND, P_THR = 0.40, 0.10, 0.5
FEATS_A = q.ALL_FEATURES
FEATS_B = ["sma20_gap", "sma50_gap", "sma100_gap", "sma200_gap", "donch_pos", "tsmom30", "tsmom90", "dd90",
           "rv20", "rv_ratio", "atr_pct", "rsi14", "volume_z20", "dist_down", "bos_up",
           "spx_sma50_gap", "spx_ret5", "spx_rv20", "rel30_cost_spx"]


def jdump(obj, path, overwrite=False):
    if os.path.exists(path) and not overwrite:
        raise SystemExit(f"{path} exists; refusing to overwrite")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


# ------------------------------------------------------------------------------------ data
def load():
    rep = json.load(open(os.path.join(DATA, "data_report.json")))
    for t, f in (("COST", "COST_1D.csv"), ("^GSPC", "SPX_1D.csv")):
        if q.file_sha256(os.path.join(DATA, f)) != rep[t]["sha256"]:
            raise SystemExit(f"{f}: sha256 mismatch with data_report.json - stop")
    df = pd.read_csv(os.path.join(DATA, "COST_1D.csv"), index_col=0, parse_dates=True)
    spx = pd.read_csv(os.path.join(DATA, "SPX_1D.csv"), index_col=0, parse_dates=True)
    d = q.add_labels(q.build_features(df), 1)            # Track A: label Close[t+1]/Close[t]-1 (as notebook)
    c = d.Close
    for n in (20, 50, 100, 200):
        d[f"sma{n}_gap"] = c / c.rolling(n).mean() - 1
    hi20, lo20 = d.High.rolling(20).max(), d.Low.rolling(20).min()
    d["donch_pos"] = (c - lo20) / (hi20 - lo20).replace(0, np.nan)
    d["tsmom30"], d["tsmom90"] = c / c.shift(30) - 1, c / c.shift(90) - 1
    d["dd90"] = c / c.rolling(90).max() - 1
    lr = np.log(c).diff()
    d["rv20"] = lr.rolling(20).std() * np.sqrt(ANN)
    d["rv_ratio"] = lr.rolling(10).std() / lr.rolling(60).std()
    sc = spx.Close.reindex(d.index)
    if sc.isna().any():
        raise SystemExit("COST dates missing in ^GSPC - stop")
    d["spx_sma50_gap"] = sc / sc.rolling(50).mean() - 1
    d["spx_ret5"] = sc / sc.shift(5) - 1
    d["spx_rv20"] = np.log(sc).diff().rolling(20).std() * np.sqrt(ANN)
    d["rel30_cost_spx"] = (c / c.shift(30)) / (sc / sc.shift(30)) - 1
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS_A + FEATS_B)
    return df, d, rep


def perf(eq):
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), "final_usd": float(eq.iloc[-1]),
            "return_%": float(100 * (eq.iloc[-1] / eq.iloc[0] - 1)),
            "cagr_%": float(100 * ((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1)) if yrs > 0 else np.nan,
            "max_dd_%": float(100 * (eq / eq.cummax() - 1).min()),
            "sharpe_ann252": float(r.mean() / r.std() * np.sqrt(ANN)) if r.std() > 0 else np.nan}


# --------------------------------------------------------------------------------- Track A
def fit_ensemble(Xw, y, fit, va, seeds, cfg, epochs=100):
    from sklearn.preprocessing import RobustScaler
    from tensorflow import keras
    from tensorflow.keras import callbacks
    sc = RobustScaler().fit(Xw[fit])
    Xtr, Xva = sc.transform(Xw[fit]), sc.transform(Xw[va])
    cw = q.class_weights(y[fit])
    models, ep = [], []
    for s in seeds:
        keras.backend.clear_session(); keras.utils.set_random_seed(s)
        m = q.build_model(Xtr.shape[1], **cfg)
        h = m.fit(Xtr, y[fit], validation_data=(Xva, y[va]), epochs=epochs, batch_size=64, class_weight=cw,
                  verbose=0, callbacks=[callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
        models.append(m); ep.append(len(h.history["loss"]))
    return sc, models, ep


def predict_ens(sc, models, X):
    Xs = sc.transform(X)
    return np.mean([m.predict(Xs, verbose=0) for m in models], axis=0)


def search_A(d):
    from sklearn.metrics import balanced_accuracy_score
    grid = list(itertools.product([3, 5, 10, 20], [0.2, 0.3, 0.5], [1e-4, 1e-3, 1e-2], [1e-3, 3e-4]))
    random.Random(0).shuffle(grid); grid = grid[:16]
    rows = []
    for i, (lb, dr, l2, lr) in enumerate(grid, 1):
        t0 = time.time()
        Xw, idx, fwd, out = q.windowed(d, FEATS_A, lb)
        tr = q.eligible_before(idx, fwd, out, VAL_START)
        theta = q.theta_from(fwd, tr, THETA_MULT); y = q.labels_from(fwd, theta)
        fit, iva = q.purged_inner_split(tr, idx, out)
        va = np.where((idx >= VAL_START) & np.isfinite(fwd) & (out < VAL_END_EXCL))[0]
        ba = []
        for s in range(3):
            sc, models, ep = fit_ensemble(Xw, y, fit, iva, [SEED + s], dict(dropout=dr, l2=l2, lr=lr))
            ba.append(balanced_accuracy_score(y[va], predict_ens(sc, models, Xw[va]).argmax(1)))
        rows.append({"lookback": lb, "dropout": dr, "l2": l2, "lr": lr, "val_balanced_acc": float(np.mean(ba)),
                     "val_ba_std": float(np.std(ba)), "n_val": len(va), "theta": theta})
        print(f"A trial {i}/16 lb={lb} dr={dr} l2={l2} lr={lr} BA={np.mean(ba):.4f} ({time.time()-t0:.0f}s)", flush=True)
    s = pd.DataFrame(rows).sort_values("val_balanced_acc", ascending=False, kind="stable")
    s.to_csv(os.path.join(RES, "A_validation_search.csv"), index=False)
    b = s.iloc[0]
    return {"track": "A", "lookback": int(b.lookback), "dropout": float(b.dropout), "l2": float(b.l2),
            "lr": float(b.lr), "val_balanced_acc": float(b.val_balanced_acc), "val_ba_std": float(b.val_ba_std),
            "chance": 1 / 3, "selection": "16-trial grid random.Random(0), purged, val 2012-2015, 3 seeds"}


def run_A(d, cfg, years, tag):
    lb = cfg["lookback"]; mc = {k: cfg[k] for k in ("dropout", "l2", "lr")}
    Xw, idx, fwd, out = q.windowed(d, FEATS_A, lb)
    preds, refits = [], []
    for Y in years:
        B, E = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        te = np.where((idx >= B) & (idx < E))[0]
        if len(te) == 0:
            continue
        tr = q.eligible_before(idx, fwd, out, B)
        theta = q.theta_from(fwd, tr, THETA_MULT); y = q.labels_from(fwd, theta)
        fit, iva = q.purged_inner_split(tr, idx, out)
        ae = float(d.loc[d.index < B, "atr_pct"].quantile(0.95))
        sc, models, ep = fit_ensemble(Xw, y, fit, iva, [SEED + s for s in range(5)], mc)
        P = predict_ens(sc, models, Xw[te])
        lab = np.where(np.isfinite(fwd[te]), y[te], -1)
        preds.append(pd.DataFrame({"p_sell": P[:, 0], "p_hold": P[:, 1], "p_buy": P[:, 2], "fwd_ret": fwd[te],
                                   "label": lab, "theta": theta, "atr_extreme": ae,
                                   "train_majority": int(np.bincount(y[tr]).argmax())}, index=idx[te]))
        refits.append({"year": Y, "train_rows": len(tr), "fit_rows": len(fit), "inner_val_rows": len(iva),
                       "last_train_outcome": str(out[tr[-1]].date()), "theta": theta, "atr_extreme": ae,
                       "class_counts_SHB": np.bincount(y[tr], minlength=3).tolist(), "epochs": ep})
        print(f"A {tag} {Y}: train {len(tr)} rows, test {len(te)}, epochs {ep}", flush=True)
    return pd.concat(preds), refits


def cls_A(p):
    from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, log_loss,
                                 precision_recall_fscore_support)
    p = p[p.label >= 0]
    y, P = p.label.values.astype(int), p[["p_sell", "p_hold", "p_buy"]].values
    pr = P.argmax(1)
    prec, rec, _, sup = precision_recall_fscore_support(y, pr, labels=[0, 1, 2], zero_division=0)
    act = pr != 1
    dir_ok = ((pr == 2) & (p.fwd_ret.values > 0)) | ((pr == 0) & (p.fwd_ret.values < 0))
    prior = np.bincount(y, minlength=3) / len(y)
    return {"n": len(y), "class_share_SHB": (np.bincount(y, minlength=3) / len(y)).round(4).tolist(),
            "accuracy": float((pr == y).mean()), "majority_baseline(train majority)": float((y == p.train_majority.values).mean()),
            "balanced_acc": float(balanced_accuracy_score(y, pr)), "chance_balanced_acc": 1 / 3,
            "macro_f1": float(f1_score(y, pr, average="macro", zero_division=0)),
            "precision_SHB": prec.round(4).tolist(), "recall_SHB": rec.round(4).tolist(),
            "confusion_rows_true_SHB": confusion_matrix(y, pr, labels=[0, 1, 2]).tolist(),
            "log_loss": float(log_loss(y, np.clip(P, 1e-7, 1), labels=[0, 1, 2])),
            "log_loss_in_window_prior(optimistic)": float(log_loss(y, np.tile(prior, (len(y), 1)), labels=[0, 1, 2])),
            "directional_signals": int(act.sum()), "directional_accuracy": float(dir_ok[act].mean()) if act.any() else np.nan,
            "pred_share_SHB": (np.bincount(pr, minlength=3) / len(pr)).round(4).tolist()}


_orig_ctx = q.make_ctx
q.make_ctx = lambda r, prow, ae: _orig_ctx(r, prow, float(prow.atr_extreme))   # per-refit ATR_EXTREME


def portfolio_A(p, d, n_shuffle=200):
    out, eqs = {}, {}
    for mode in ("FULL", "NN", "AMD"):
        eq, log, summ = q.simulate(p, d, atr_extreme=np.nan, mode=mode)
        out[mode] = {**perf(eq), **summ}; eqs[mode] = eq
        if mode == "FULL":
            log.to_csv(os.path.join(RES, f"_tmp_A_FULL_log.csv"), index=False)
            out[mode]["exposure_%"] = float(100 * (log.units > 0).mean())
    bh = q.buy_hold(eqs["FULL"].index, d, INITIAL, FEE, SLIP)
    out["Buy&Hold"] = perf(bh); eqs["Buy&Hold"] = bh
    rng = np.random.default_rng(0); P = p[["p_sell", "p_hold", "p_buy"]].values
    shuf = []
    for _ in range(n_shuffle):
        ps = p.copy(); ps[["p_sell", "p_hold", "p_buy"]] = P[rng.permutation(len(P))]
        shuf.append(q.simulate(ps, d, atr_extreme=np.nan, mode="FULL")[0].iloc[-1])
    shuf = np.array(shuf)
    out["shuffled_FULL"] = {"runs": n_shuffle, "median_final_usd": float(np.median(shuf)),
                            "p5": float(np.percentile(shuf, 5)), "p95": float(np.percentile(shuf, 95)),
                            "share_real_beats": float((eqs["FULL"].iloc[-1] > shuf).mean())}
    return out, pd.DataFrame(eqs)


# --------------------------------------------------------------------------------- Track B
def target_B(d, H):
    fwd = d.Open.shift(-(1 + H)) / d.Open.shift(-1) - 1
    out = pd.Series(d.index, index=d.index).shift(-(1 + H))
    return fwd, (fwd > 0).astype(float).where(fwd.notna()), out


def rows_B(d, out, fwd, lo=None, hi_excl=None, outcome_before=None):
    m = fwd.notna() & out.notna()
    if lo is not None: m &= d.index >= lo
    if hi_excl is not None: m &= d.index < hi_excl
    if outcome_before is not None: m &= out < outcome_before
    return d.index[m]


def make_model(kind, p):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p, class_weight="balanced", max_iter=2000))
    if kind == "HGB":
        return HistGradientBoostingClassifier(max_depth=p, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                              class_weight="balanced", random_state=SEED)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=p, max_features="sqrt",
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)


def cls_B(y, p, train_y):
    from scipy.stats import binomtest
    from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                                 precision_score, recall_score)
    y = np.asarray(y, int); pr = (np.asarray(p) > P_THR).astype(int); maj = int(np.mean(train_y) >= 0.5)
    k, n = int((pr == y).sum()), len(y); base = float(np.mean(y == maj))
    return {"n": n, "up_share": float(y.mean()), "accuracy": k / n, f"majority_baseline(train maj={maj})": base,
            "always_up_acc": float(y.mean()), "balanced_acc": float(balanced_accuracy_score(y, pr)),
            "macro_f1": float(f1_score(y, pr, average="macro", zero_division=0)),
            "prec_up": float(precision_score(y, pr, zero_division=0)), "rec_up": float(recall_score(y, pr, zero_division=0)),
            "prec_down": float(precision_score(y, pr, pos_label=0, zero_division=0)),
            "rec_down": float(recall_score(y, pr, pos_label=0, zero_division=0)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "pred_up_share": float(pr.mean()),
            "p_acc>majority": float(binomtest(k, n, min(max(base, 1e-9), 1 - 1e-9), alternative="greater").pvalue),
            "confusion[[TN,FP],[FN,TP]]": confusion_matrix(y, pr, labels=[0, 1]).tolist()}


def simulate_w(w, px, initial=INITIAL, fee=FEE, slip=SLIP, band=BAND):
    cash, units = initial, 0.0; eq = {w.index[0]: initial}; fees = slipc = turn = 0.0; n_tr = 0
    for t, tgt in w.items():
        pos = px.index.get_loc(t)
        if pos + 1 >= len(px): break
        o, cl, nxt = float(px.Open.iloc[pos + 1]), float(px.Close.iloc[pos + 1]), px.index[pos + 1]
        E = cash + units * o; cur = units * o / E if E > 0 else 0.0
        if ((tgt > 0) != (units > 0)) or abs(tgt - cur) > band:
            du = (tgt * E / o if tgt > 0 else 0.0) - units
            if du > 0:
                price = o * (1 + slip); du = min(du, cash / (price * (1 + fee)))
                cash -= du * price * (1 + fee); units += du
            else:
                qn = -du; price = o * (1 - slip); cash += qn * price * (1 - fee); units -= qn
                if tgt == 0: units = 0.0
            fees += abs(du) * price * fee; slipc += abs(du) * o * slip; turn += abs(du) * price; n_tr += 1
        eq[nxt] = cash + units * cl
    eq = pd.Series(eq)
    return eq, {"trades": n_tr, "fees_usd": fees, "slippage_usd": slipc, "turnover_usd": turn,
                "exposure_%": float(100 * (w.iloc[:len(eq) - 1] > 0).mean()), "open_units": units}


def search_B(d):
    grid = [(H, k, p) for H in (1, 3, 5) for k, ps in (("LR", (0.01, 0.1, 1.0)), ("HGB", (2, 3)), ("RF", (20, 50)))
            for p in ps]
    res = []
    for H, kind, p in grid:
        fwd, y, out = target_B(d, H)
        tr = rows_B(d, out, fwd, hi_excl=VAL_START, outcome_before=VAL_START)
        va = rows_B(d, out, fwd, lo=VAL_START, outcome_before=VAL_END_EXCL)
        m = make_model(kind, p).fit(d.loc[tr, FEATS_B], y[tr])
        pv = m.predict_proba(d.loc[va, FEATS_B])[:, 1]
        res.append({"H": H, "model": kind, "param": p, **cls_B(y[va], pv, y[tr])})
        print(f"B H={H} {kind}({p}) val BA={res[-1]['balanced_acc']:.4f}", flush=True)
    r = pd.DataFrame(res)
    r["rank_kind"] = r.model.map({"LR": 0, "HGB": 1, "RF": 2}); r["order"] = range(len(r))
    r["ba_r"] = r.balanced_acc.round(6)
    r = r.sort_values(["ba_r", "rank_kind", "order"], ascending=[False, True, True])
    r.drop(columns=["rank_kind", "order", "ba_r"]).to_csv(os.path.join(RES, "B_validation_search.csv"), index=False)
    b = r.iloc[0]
    return {"track": "B", "H": int(b.H), "model": b.model, "param": float(b.param) if b.model == "LR" else int(b.param),
            "val_balanced_acc": float(b.balanced_acc), "val_accuracy": float(b.accuracy),
            "val_p_acc>majority": float(b["p_acc>majority"]),
            "selection": "21-config grid, val 2012-2015 balanced accuracy, ties LR<HGB<RF"}


def run_B(d, cfg, years, tag):
    H = cfg["H"]; fwd, y, out = target_B(d, H)
    ps, refits = [], []
    for Y in years:
        B, E = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        te = d.index[(d.index >= B) & (d.index < E)]
        if len(te) == 0:
            continue
        tr = rows_B(d, out, fwd, hi_excl=B, outcome_before=B)
        m = make_model(cfg["model"], cfg["param"]).fit(d.loc[tr, FEATS_B], y[tr])
        ps.append(pd.DataFrame({"p_up": m.predict_proba(d.loc[te, FEATS_B])[:, 1], "y": y[te], "fwd": fwd[te],
                                "train_up_share": float(y[tr].mean())}, index=te))
        refits.append({"year": Y, "train_rows": len(tr), "last_train_outcome": str(out[tr].max().date())})
        print(f"B {tag} {Y}: train {len(tr)}, test {len(te)}", flush=True)
    return pd.concat(ps), refits


def portfolio_B(p, d, n_shuffle=200):
    idx = p.index
    volw = (VOL_TARGET / d.rv20).clip(upper=1.0)
    w = ((p.p_up > P_THR).astype(float) * volw.reindex(idx)).fillna(0.0)
    cc = d.Close; hi, lo = d.High.rolling(20).max().shift(1), d.Low.rolling(10).min().shift(1)
    don, posn = [], 0.0
    for t in d.index:
        posn = 1.0 if cc[t] > hi[t] else (0.0 if cc[t] < lo[t] else posn); don.append(posn)
    don = pd.Series(don, index=d.index)
    ws = {"Model": w, "Buy&Hold": pd.Series(1.0, index=idx),
          "SMA50 vol-target (no model)": ((cc > cc.rolling(50).mean()).astype(float) * volw).reindex(idx),
          "Donchian 20/10": don.reindex(idx), "Always cash": pd.Series(0.0, index=idx)}
    out, eqs = {}, {}
    for k, wk in ws.items():
        eq, s = simulate_w(wk, d); out[k] = {**perf(eq), **s}; eqs[k] = eq
    rng = np.random.default_rng(0); sig = (p.p_up > P_THR).values; vw = volw.reindex(idx).values
    shuf = np.array([simulate_w(pd.Series(rng.permutation(sig) * vw, index=idx), d)[0].iloc[-1] for _ in range(n_shuffle)])
    out["shuffled_signal"] = {"runs": n_shuffle, "median_final_usd": float(np.median(shuf)),
                              "share_real_beats": float((eqs["Model"].iloc[-1] > shuf).mean())}
    return out, pd.DataFrame(eqs)


# ------------------------------------------------------------------------------------ stages
def env():
    pk = {}
    for p in ["numpy", "pandas", "scikit-learn", "tensorflow", "scipy", "yfinance"]:
        try: pk[p] = md.version(p)
        except md.PackageNotFoundError: pk[p] = None
    return {"python": sys.version.split()[0], **pk}


def stage_search():
    os.makedirs(FROZEN, exist_ok=True); os.makedirs(RES, exist_ok=True)
    for f in ("config_A.json", "config_B.json"):
        if os.path.exists(os.path.join(FROZEN, f)):
            raise SystemExit(f"frozen/{f} exists; selection already done - refusing to redo")
    df, d, rep = load()
    print("feature rows", d.index.min().date(), "->", d.index.max().date(), len(d), flush=True)
    cB = search_B(d); cB.update(env=env(), data_sha=rep["COST"]["sha256"]); jdump(cB, os.path.join(FROZEN, "config_B.json"))
    print("FROZEN B:", cB, flush=True)
    cA = search_A(d); cA.update(env=env(), data_sha=rep["COST"]["sha256"]); jdump(cA, os.path.join(FROZEN, "config_A.json"))
    print("FROZEN A:", cA, flush=True)


def stage_eval(kind):
    cA = json.load(open(os.path.join(FROZEN, "config_A.json")))
    cB = json.load(open(os.path.join(FROZEN, "config_B.json")))
    df, d, rep = load()
    if kind == "holdout":
        lock = os.path.join(FROZEN, "HOLDOUT_LOCK.json")
        if os.path.exists(lock):
            raise SystemExit("Holdout already evaluated (frozen/HOLDOUT_LOCK.json). It runs once - refusing.")
        jdump({"started": pd.Timestamp.now().isoformat(), "config_A": cA, "config_B": cB,
               "data_sha": rep["COST"]["sha256"]}, lock)
        years = range(HOLD_FIRST, d.index.max().year + 1)
    else:
        years = CONF_YEARS
    tag = kind
    pB, rB = run_B(d, cB, years, tag)
    lab = pB.y.notna()
    trn_y = (pB.train_up_share >= 0.5).astype(int)  # majority per refit
    clsB = cls_B(pB.y[lab], pB.p_up[lab], trn_y[lab].values)
    portB, eqB = portfolio_B(pB, d)
    pA, rA = run_A(d, cA, years, tag)
    clsA = cls_A(pA)
    portA, eqA = portfolio_A(pA, d)
    os.replace(os.path.join(RES, "_tmp_A_FULL_log.csv"), os.path.join(RES, f"A_{tag}_FULL_daily_log.csv"))
    pA.to_csv(os.path.join(RES, f"A_{tag}_predictions.csv")); pB.to_csv(os.path.join(RES, f"B_{tag}_predictions.csv"))
    eqA.to_csv(os.path.join(RES, f"A_{tag}_equity.csv")); eqB.to_csv(os.path.join(RES, f"B_{tag}_equity.csv"))
    summary = {"window": tag, "years": list(years), "decisions": [str(pA.index.min().date()), str(pA.index.max().date())],
               "trackA": {"config": cA, "refits": rA, "classification": clsA, "portfolio": portA},
               "trackB": {"config": cB, "refits": rB, "classification": clsB, "portfolio": portB},
               "env": env(), "data_sha": rep["COST"]["sha256"],
               "pending_forward_signal": {"decision_date": str(pA.index.max().date()),
                                          "A_probs_SHB": pA.iloc[-1][["p_sell", "p_hold", "p_buy"]].round(4).tolist(),
                                          "B_p_up": round(float(pB.p_up.iloc[-1]), 4)}}
    jdump(summary, os.path.join(RES, f"summary_{tag}.json"))
    print(json.dumps({k: summary[k] for k in ("window", "decisions")}), flush=True)
    for t in ("trackA", "trackB"):
        print(t, json.dumps(summary[t]["classification"], default=str), flush=True)
        print(t, json.dumps(summary[t]["portfolio"], default=str), flush=True)


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st == "search": stage_search()
    elif st in ("confirm", "holdout"): stage_eval(st)
    else: raise SystemExit(__doc__)
