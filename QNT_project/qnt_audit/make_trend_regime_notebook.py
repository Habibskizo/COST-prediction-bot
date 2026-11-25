"""Builds QNT_Trend_Regime_Model.ipynb (pre-registered in AUDIT_NOTES 4h). Refuses to overwrite."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "QNT_Trend_Regime_Model.ipynb")

CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md("""# QNT/USD — Trend-Regime Model (binary next-open target, purged walk-forward)
**Paper research only. Not investment advice.** The protocol is pre-registered in `AUDIT_NOTES.md` §4h, written before this notebook was run.

> **Disclosure.** This design was created on 2026-11-21, *after* it was known that QNT fell about 51% in Oct–Nov 2026.
> The Oct–Nov 2026 result is therefore **post-hoc**: it is not a clean out-of-sample test. Clean evidence starts with decisions on 2026-11-22.

The methodology matches the audited notebook:
* the chronological roles are train, validation (2022–2023), walk-forward confirmation (2024 → 2026-09) and a frozen test (from 2026-09-30);
* every split is purged on explicit label outcome dates;
* scalers and models are fit on training rows only;
* decisions are made at close t and filled at open t+1, with fee 0.10% and slippage 0.05% per side;
* results are compared against simple baselines.""")

code("""import os, sys, json, hashlib, random, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from importlib import metadata as md
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, log_loss, brier_score_loss)
warnings.filterwarnings("ignore")
sys.path.insert(0, "qnt_audit"); import qnt_core as q   # tested feature code + CSV checks

SEED = 42; random.seed(SEED); np.random.seed(SEED)
CSV_PATH = "QNT_USD_1D_clean_New.csv"
VAL_START, VAL_END_EXCL = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-01-01")
CONF_START, B = pd.Timestamp("2024-01-01"), pd.Timestamp("2026-09-30")   # B = first frozen-test decision
CLEAN_FROM = pd.Timestamp("2026-11-22")                                   # decisions designed-blind
STEP = 30
INITIAL, FEE, SLIP = 1_000_000.0, 0.001, 0.0005
VOL_TARGET, BAND, P_THR = 0.40, 0.10, 0.5
OUT, BUNDLE = "audit_results", "paper_bundle_trend_regime_20260930"
os.makedirs(OUT, exist_ok=True)
print({p: md.version(p) for p in ["numpy", "pandas", "scikit-learn", "yfinance"]}, sys.version.split()[0])""")

code("""# ---- Data: QNT CSV (validated) ----
df = q.load_qnt_csv(CSV_PATH)          # raises on duplicates / missing days / bad prices
QNT_SHA = q.file_sha256(CSV_PATH)
print(f"QNT {df.index.min().date()} -> {df.index.max().date()} | rows {len(df)} | sha256 {QNT_SHA[:16]}")
bad = ((df.High < df[["Open","Close","Low"]].max(axis=1)) | (df.Low > df[["Open","Close","High"]].min(axis=1))).sum()
assert bad == 0, "OHLC inconsistency"

# ---- Data: BTC-USD daily (yfinance, UTC 00:00 bars, same convention as the QNT file) ----
import yfinance as yf
raw = yf.download("BTC-USD", start="2018-01-01", end=str((df.index.max() + pd.Timedelta(days=2)).date()),
                  interval="1d", auto_adjust=False, progress=False, threads=False)
if raw is None or raw.empty: raise RuntimeError("BTC download failed - stop (do not invent data)")
if isinstance(raw.columns, pd.MultiIndex): raw.columns = raw.columns.get_level_values(0)
raw.index = pd.to_datetime(raw.index).tz_localize(None)
btc = raw[["Open", "Close"]].loc[:df.index.max()].astype(float)
os.makedirs("data_snapshots", exist_ok=True)
_tmp = "data_snapshots/_btc_tmp.csv"; btc.to_csv(_tmp)
BTC_SHA = q.file_sha256(_tmp); os.replace(_tmp, f"data_snapshots/BTC_USD_1D_{btc.index.max().date()}_{BTC_SHA[:12]}.csv")
missing_btc = df.index.difference(btc.index)
print(f"BTC {btc.index.min().date()} -> {btc.index.max().date()} | QNT dates missing in BTC: {len(missing_btc)} | sha256 {BTC_SHA[:16]}")
# Same-date check: QNT Open(t) == QNT Close(t-1) in this file -> UTC-midnight bars, as are yfinance BTC bars.
print("QNT open==prev close share (last 365d):", round(float((df.Open/df.Close.shift(1)-1).abs().tail(365).lt(1e-6).mean()), 3))""")

code("""# ---- Features (all use data available at the close of t) ----
d = q.build_features(df)                      # audited port of the original feature code
c = d.Close
for n in (20, 50, 100, 200): d[f"sma{n}_gap"] = c / c.rolling(n).mean() - 1
hi20, lo20 = d.High.rolling(20).max(), d.Low.rolling(20).min()
d["donch_pos"] = (c - lo20) / (hi20 - lo20).replace(0, np.nan)
d["tsmom30"], d["tsmom90"] = c / c.shift(30) - 1, c / c.shift(90) - 1
d["dd90"] = c / c.rolling(90).max() - 1
lr = np.log(c).diff()
d["rv20"] = lr.rolling(20).std() * np.sqrt(365)
d["rv_ratio"] = lr.rolling(10).std() / lr.rolling(60).std()
bc = btc.Close.reindex(d.index).ffill(limit=2)     # at most 2 stale days allowed
d["btc_sma50_gap"] = bc / bc.rolling(50).mean() - 1
d["btc_ret5"] = bc / bc.shift(5) - 1
d["btc_rv20"] = np.log(bc).diff().rolling(20).std() * np.sqrt(365)
d["rel30_qnt_btc"] = (c / c.shift(30)) / (bc / bc.shift(30)) - 1
FEATURES = ["sma20_gap", "sma50_gap", "sma100_gap", "sma200_gap", "donch_pos", "tsmom30", "tsmom90", "dd90",
            "rv20", "rv_ratio", "atr_pct", "rsi14", "volume_z20", "dist_down", "bos_up",
            "btc_sma50_gap", "btc_ret5", "btc_rv20", "rel30_qnt_btc"]
d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
assert d.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all(), "gap in feature rows"
# Causality check: recompute on data truncated at random dates; features at t must not change.
rng = np.random.default_rng(0)
for t in d.index[rng.choice(len(d) - 5, 5, replace=False)]:
    dd = q.build_features(df.loc[:t]); cc = dd.Close
    assert abs((cc / cc.rolling(50).mean() - 1).loc[t] - d.loc[t, "sma50_gap"]) < 1e-12
print(f"feature rows {d.index.min().date()} -> {d.index.max().date()} ({len(d)}), {len(FEATURES)} features")""")

code("""# ---- Target with explicit outcome dates; purge helpers ----
def target(H):
    \"\"\"y_t = 1 if Open[t+1+H]/Open[t+1]-1 > 0; outcome known at the open of t+1+H.\"\"\"
    fwd = d.Open.shift(-(1 + H)) / d.Open.shift(-1) - 1
    out = pd.Series(d.index, index=d.index).shift(-(1 + H))
    return fwd, (fwd > 0).astype(float).where(fwd.notna()), out

def rows(out, fwd, lo=None, hi_excl=None, outcome_before=None):
    m = fwd.notna() & out.notna()
    if lo is not None: m &= d.index >= lo
    if hi_excl is not None: m &= d.index < hi_excl
    if outcome_before is not None: m &= out < outcome_before
    return d.index[m]

# unit tests of the purge rule
for H in (1, 3, 5):
    fwd, y, out = target(H)
    tr = rows(out, fwd, hi_excl=VAL_START, outcome_before=VAL_START)
    assert (out[tr] < VAL_START).all() and tr.max() == VAL_START - pd.Timedelta(days=H + 2)
print("purge tests passed for H = 1, 3, 5")

def make_model(kind, p):
    if kind == "LR":  return make_pipeline(StandardScaler(), LogisticRegression(C=p, class_weight="balanced", max_iter=2000))
    if kind == "HGB": return HistGradientBoostingClassifier(max_depth=p, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                                            class_weight="balanced", random_state=SEED)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=p, max_features="sqrt", class_weight="balanced_subsample",
                                  random_state=SEED, n_jobs=-1)

def cls_metrics(y, p, train_y):
    y = np.asarray(y, int); pr = (np.asarray(p) > P_THR).astype(int); maj = int(np.mean(train_y) >= 0.5)
    k = int((pr == y).sum()); n = len(y); base = max(np.mean(y == maj), 1e-9)
    return {"n": n, "up_share": float(y.mean()), "accuracy": k / n, "majority_baseline(train maj=%d)" % maj: float(np.mean(y == maj)),
            "always_up_acc": float(y.mean()), "balanced_acc": balanced_accuracy_score(y, pr),
            "macro_f1": f1_score(y, pr, average="macro", zero_division=0),
            "prec_up": precision_score(y, pr, zero_division=0), "rec_up": recall_score(y, pr, zero_division=0),
            "prec_down": precision_score(y, pr, pos_label=0, zero_division=0), "rec_down": recall_score(y, pr, pos_label=0, zero_division=0),
            "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]), "brier": brier_score_loss(y, p),
            "p_acc>majority": binomtest(k, n, min(base, 1 - 1e-9), alternative="greater").pvalue,
            "confusion[[TN,FP],[FN,TP]]": confusion_matrix(y, pr, labels=[0, 1]).tolist()}""")

code("""# ---- Portfolio simulator (long/cash, target weights, next-open fills, costs) + unit tests ----
def simulate_w(w, px=None, initial=INITIAL, fee=FEE, slip=SLIP, band=BAND):
    px = d if px is None else px
    cash, units = initial, 0.0; eq = {w.index[0]: initial}; fees = slipc = turn = 0.0; n_trades = 0
    for t, tgt in w.items():
        pos = px.index.get_loc(t)
        if pos + 1 >= len(px): break                       # no next session yet -> pending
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
            fees += abs(du) * price * fee; slipc += abs(du) * o * slip; turn += abs(du) * price; n_trades += 1
        eq[nxt] = cash + units * cl
    eq = pd.Series(eq)
    return eq, {"trades": n_trades, "fees_usd": fees, "slippage_usd": slipc, "turnover_usd": turn,
                "exposure_%": float(100 * (w.iloc[:len(eq) - 1] > 0).mean()), "open_units": units}

def perf(eq):
    r = eq.pct_change().dropna()
    return {"start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), "final_usd": float(eq.iloc[-1]),
            "return_%": float(100 * (eq.iloc[-1] / INITIAL - 1)), "max_dd_%": float(100 * (eq / eq.cummax() - 1).min()),
            "sharpe_ann365": float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else np.nan}

_px = pd.DataFrame({"Open": [100., 110, 120, 120], "Close": [105., 115, 120, 120]}, index=pd.date_range("2020-01-01", periods=4))
e, _ = simulate_w(pd.Series(0.0, index=_px.index[:3]), _px); assert (e == INITIAL).all()
e, s = simulate_w(pd.Series(1.0, index=_px.index[:3]), _px)
u = INITIAL / (110 * (1 + SLIP) * (1 + FEE)); assert abs(e.iloc[1] - u * 115) < 1e-6 and s["trades"] == 1
e, s = simulate_w(pd.Series([1.0, 0.0, 0.0], index=_px.index[:3]), _px)
assert abs(e.iloc[2] - u * 120 * (1 - SLIP) * (1 - FEE)) < 1e-6 and s["trades"] == 2
e, s = simulate_w(pd.Series([1.0, 0.95, 0.95], index=_px.index[:3]), _px); assert s["trades"] == 1   # band
print("simulator tests passed")

def strat_weights(p):
    \"\"\"Pre-registered rule: long only if P(up) > 0.5, sized to a 40% annualised vol target, cap 1x.\"\"\"
    return ((p > P_THR).astype(float) * (VOL_TARGET / d.rv20.reindex(p.index)).clip(upper=1.0)).fillna(0.0)

def baseline_weights(idx):
    cc = d.Close; volw = (VOL_TARGET / d.rv20).clip(upper=1.0)
    don = []; posn = 0.0
    hi, lo = d.High.rolling(20).max().shift(1), d.Low.rolling(10).min().shift(1)
    for t in d.index:
        posn = 1.0 if cc[t] > hi[t] else (0.0 if cc[t] < lo[t] else posn); don.append(posn)
    don = pd.Series(don, index=d.index)
    return {"Buy&Hold": pd.Series(1.0, index=idx),
            "SMA50 vol-target (no model)": ((cc > cc.rolling(50).mean()).astype(float) * volw).reindex(idx),
            "Donchian 20/10": don.reindex(idx), "Always cash": pd.Series(0.0, index=idx)}""")

code("""# ---- Stage 1: validation-only selection (train outcomes < 2022-01-01; validation 2022-2023) ----
GRID = [(H, k, p) for H in (1, 3, 5) for k, ps in (("LR", (0.01, 0.1, 1.0)), ("HGB", (2, 3)), ("RF", (20, 50))) for p in ps]
res = []
for H, kind, p in GRID:
    fwd, y, out = target(H)
    tr = rows(out, fwd, hi_excl=VAL_START, outcome_before=VAL_START)
    va = rows(out, fwd, lo=VAL_START, outcome_before=VAL_END_EXCL)
    m = make_model(kind, p).fit(d.loc[tr, FEATURES], y[tr])
    pv = m.predict_proba(d.loc[va, FEATURES])[:, 1]
    r = cls_metrics(y[va], pv, y[tr]); res.append({"H": H, "model": kind, "param": p, "n_train": len(tr), **r})
search = pd.DataFrame(res)
search["simplicity"] = search.model.map({"LR": 0, "HGB": 1, "RF": 2})
search = search.sort_values(["balanced_acc", "simplicity"], ascending=[False, True]).reset_index(drop=True)
search.drop(columns=["confusion[[TN,FP],[FN,TP]]"]).to_csv(f"{OUT}/trend_regime_validation_search.csv", index=False)
display(search[["H", "model", "param", "n", "up_share", "accuracy", "balanced_acc", "macro_f1", "log_loss", "p_acc>majority"]].round(3))
SEL = search.iloc[0]; H_SEL, KIND, PARAM = int(SEL.H), SEL.model, SEL.param
print(f"FROZEN SELECTION: H={H_SEL}, model={KIND}, param={PARAM}  (validation balanced acc {SEL.balanced_acc:.3f})")""")

code("""# ---- Stage 2: walk-forward confirmation 2024-01-01 -> 2026-09-29 (report only, no reselection) ----
fwd, y, out = target(H_SEL)
conf_dec = d.index[(d.index >= CONF_START) & (d.index < B)]
probs = []
for fs in conf_dec[::STEP]:
    fe = fs + pd.Timedelta(days=STEP)
    tr = rows(out, fwd, hi_excl=fs, outcome_before=fs)
    te = d.index[(d.index >= fs) & (d.index < min(fe, B))]
    m = make_model(KIND, PARAM).fit(d.loc[tr, FEATURES], y[tr])
    probs.append(pd.Series(m.predict_proba(d.loc[te, FEATURES])[:, 1], index=te))
p_conf = pd.concat(probs)
lab = p_conf.index[(out[p_conf.index] < B).values & fwd[p_conf.index].notna().values]
conf_cls = cls_metrics(y[lab], p_conf[lab], y[rows(out, fwd, hi_excl=CONF_START, outcome_before=CONF_START)])
print("CONFIRMATION classification:"); print(pd.Series(conf_cls))
w_conf = strat_weights(p_conf).loc[:B - pd.Timedelta(days=2)]    # last fill/mark strictly before B
conf_port = {"MODEL strategy": perf(simulate_w(w_conf)[0])}
for k, w in baseline_weights(w_conf.index).items(): conf_port[k] = perf(simulate_w(w)[0])
display(pd.DataFrame(conf_port).T)""")

code("""# ---- Stage 3: FROZEN TEST from 2026-09-30 (single fit on outcomes < B, never refit) ----
tr = rows(out, fwd, hi_excl=B, outcome_before=B)
model = make_model(KIND, PARAM).fit(d.loc[tr, FEATURES], y[tr])
test_dec = d.index[d.index >= B]
p_test = pd.Series(model.predict_proba(d.loc[test_dec, FEATURES])[:, 1], index=test_dec)
known = test_dec[fwd[test_dec].notna().values]
print(f"trained on {len(tr)} labels, last outcome {out[tr].max().date()} (< {B.date()})")
test_cls = cls_metrics(y[known], p_test[known], y[tr])
print(f"TEST classification ({known.min().date()}..{known.max().date()}, post-hoc window):"); print(pd.Series(test_cls))

w_test = strat_weights(p_test)
eq_m, st_m = simulate_w(w_test)
test_port = {"MODEL strategy": {**perf(eq_m), **st_m}}
eqs = {"MODEL strategy": eq_m}
for k, w in baseline_weights(w_test.index).items():
    e_, s_ = simulate_w(w); eqs[k] = e_; test_port[k] = {**perf(e_), **s_}
T = pd.DataFrame(test_port).T; display(T)

rng = np.random.default_rng(0); sig = (p_test > P_THR).values; volw = (VOL_TARGET / d.rv20.reindex(test_dec)).clip(upper=1).values
shuf = np.array([perf(simulate_w(pd.Series(rng.permutation(sig) * volw, index=test_dec))[0])["return_%"] for _ in range(200)])
real = T.loc["MODEL strategy", "return_%"]
print(f"Shuffled-signal benchmark: median {np.median(shuf):+.2f}% | 5-95% [{np.percentile(shuf,5):+.2f}, {np.percentile(shuf,95):+.2f}] | model beats {np.mean(shuf < real):.0%}")
costs = {f"fee {f:.2%}+slip {s_:.2%}": perf(simulate_w(w_test, fee=f, slip=s_)[0])["return_%"] for f, s_ in [(0.001, 0.0005), (0.003, 0.001), (0.005, 0.002)]}
print("cost sensitivity:", {k: round(v, 2) for k, v in costs.items()})
clean = p_test.index[p_test.index >= CLEAN_FROM]
print(f"Clean (designed-blind) decisions so far: {len(clean)}")""")

code("""# ---- Outputs, bundle (never overwritten), plot ----
pd.DataFrame(eqs).to_csv(f"{OUT}/trend_regime_test_equity.csv")
pd.DataFrame({"p_up": p_test, "weight": w_test, "fwd": fwd[test_dec], "y": y[test_dec]}).to_csv(f"{OUT}/trend_regime_test_predictions.csv")
import joblib
meta = {"H": H_SEL, "model": KIND, "param": float(PARAM), "features": FEATURES, "train_last_outcome": str(out[tr].max().date()),
        "boundary": str(B.date()), "qnt_sha256": QNT_SHA, "btc_sha256": BTC_SHA, "vol_target": VOL_TARGET, "band": BAND,
        "p_threshold": P_THR, "fee": FEE, "slippage": SLIP, "sklearn": md.version("scikit-learn")}
if not os.path.exists(BUNDLE):
    os.makedirs(BUNDLE); joblib.dump(model, f"{BUNDLE}/model.joblib")
    json.dump(meta, open(f"{BUNDLE}/metadata.json", "w"), indent=2); print("saved", BUNDLE)
else:
    old = json.load(open(f"{BUNDLE}/metadata.json"))
    same = {k: old.get(k) == meta[k] for k in ("H", "model", "param", "features", "train_last_outcome")}
    print("bundle exists; frozen spec unchanged:", all(same.values()), same)
summary = {"validation_selection": SEL.drop("confusion[[TN,FP],[FN,TP]]").to_dict(), "confirmation_cls": conf_cls,
           "confirmation_portfolio": conf_port, "test_cls": test_cls, "test_portfolio": test_port,
           "shuffle_median_%": float(np.median(shuf)), "model_beats_shuffle_%": float(100 * np.mean(shuf < real)), "meta": meta}
json.dump(summary, open(f"{OUT}/trend_regime_summary.json", "w"), indent=1, default=str)
ax = (pd.DataFrame(eqs) / 1e6).plot(figsize=(12, 4), title="Frozen test from 2026-09-30 (USD millions) - post-hoc window until 2026-11-22")
ax.axvline(CLEAN_FROM, color="k", ls=":"); plt.show()""")

md("""## Interpretation rules
* Oct 1 – Nov 21 2026 is **post-hoc**: the design was made after the market direction was known. Report it, but don't call it proof.
* Do not change H, the model, features, thresholds, the vol target or costs after looking at the test numbers. Any change creates a new model and needs new, future-only evaluation.
* A long/cash rule in a falling market gains mostly by being in cash. Compare it with the "Always cash" and "SMA50 vol-target (no model)" baselines and with the shuffled benchmark.
* Fewer than about 60 test decisions cannot establish an edge.""")


def main():
    if os.path.exists(DST):
        raise SystemExit(f"{DST} exists; refusing to overwrite")
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    json.dump(nb, open(DST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", DST, len(CELLS), "cells")


if __name__ == "__main__":
    main()
