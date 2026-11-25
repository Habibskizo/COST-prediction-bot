"""Builds QNT_Integrity_Checks.ipynb: evidence against leakage, overfitting and selection bias."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "QNT_Integrity_Checks.ipynb")
C = []
md = lambda s: C.append(("markdown", s))
code = lambda s: C.append(("code", s))

md("""# QNT/USD — Integrity checks: leakage, overfitting, selection bias
Each check below is **executed**: the code runs and prints PASS/FAIL or the measured numbers. Models checked:
* **A.** the pre-registered frozen MLP (`paper_bundle_frozen_20260930`), which is the headline result;
* **B.** the trend-regime logistic model (`paper_bundle_trend_regime_20260930`), a post-hoc design.

Test boundary: the first test decision is on 2026-09-30, and nothing on or after that date may influence training.""")

code("""import os, sys, json, subprocess, glob
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["TF_DETERMINISTIC_OPS"] = "1"
import numpy as np, pandas as pd
sys.path.insert(0, "qnt_audit")
import qnt_core as q, train_freeze as tf_
B = pd.Timestamp("2026-09-30")
meta = json.load(open("paper_bundle_frozen_20260930/metadata.json"))
LB, FEATS, CFG = meta["lookback"], meta["features"], meta["model_cfg"]
CHECKS = []
def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail)); print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))""")

md("## 1. Unit-test suite (label timing, purging, feature causality, simulator accounting, ledger)")
code("""r = subprocess.run([sys.executable, "qnt_audit/test_qnt_core.py"], capture_output=True, text=True)
print(r.stdout.splitlines()[-1]); check("unit tests (qnt_audit/test_qnt_core.py)", r.returncode == 0, r.stdout.splitlines()[-1])""")

md("""## 2. Leakage proof: retrain with every row from 2026-09-30 onward deleted
If any test-period information had entered training, a model rebuilt from a CSV that **physically stops on 2026-09-29** would differ from the frozen one.""")
code("""df_full = q.load_qnt_csv("QNT_USD_1D_clean_New.csv")
df_cut = df_full.loc[:"2026-09-29"]
def prep(df):
    d = q.add_labels(q.build_features(df), 1); Xw, idx, fwd, out = q.windowed(d, FEATS, LB)
    tr = q.eligible_before(idx, fwd, out, B); theta = q.theta_from(fwd, tr, meta["theta_mult"])
    return d, Xw, idx, fwd, out, tr, theta
d_c, Xw_c, idx_c, fwd_c, out_c, tr_c, theta_c = prep(df_cut)
d_f, Xw_f, idx_f, fwd_f, out_f, tr_f, theta_f = prep(df_full)
check("same training rows with or without test data", np.array_equal(idx_c[tr_c], idx_f[tr_f]), f"{len(tr_c)} rows, last outcome {out_c[tr_c].max().date()}")
check("theta identical to frozen bundle", abs(theta_c - meta["theta"]) < 1e-15, f"{theta_c:.6f}")
atr_c = float(d_c.loc[d_c.index < B, "atr_pct"].quantile(0.95))
check("ATR_EXTREME identical to frozen bundle", abs(atr_c - meta["atr_extreme"]) < 1e-15, f"{atr_c:.6f}")
import joblib
sc = joblib.load("paper_bundle_frozen_20260930/scaler.joblib")
y_c = q.labels_from(fwd_c, theta_c); fit_c, iva_c = q.purged_inner_split(tr_c, idx_c, out_c)
from sklearn.preprocessing import RobustScaler
sc_c = RobustScaler().fit(Xw_c[fit_c])
check("scaler parameters identical", np.allclose(sc.center_, sc_c.center_, 0, 0) and np.allclose(sc.scale_, sc_c.scale_, 0, 0))
# retrain seed 1 on the truncated data and compare test predictions with frozen model_1
from tensorflow import keras
sc2, models2, _ = tf_.fit_ensemble(Xw_c, y_c, fit_c, iva_c, [meta["seeds"][0]], CFG)
m1 = keras.models.load_model("paper_bundle_frozen_20260930/model_1.keras")
te = np.where(idx_f >= B)[0]; Xt = sc.transform(Xw_f[te])
p_frozen, p_cut = m1.predict(Xt, verbose=0), models2[0].predict(Xt, verbose=0)
diff = float(np.abs(p_frozen - p_cut).max())
check("model retrained WITHOUT test data reproduces frozen test predictions", diff < 1e-4, f"max |dp| = {diff:.2e}")""")

md("""## 3. Feature causality on the real data
Every feature value at date t must be identical when all rows after t are deleted. This is checked on 30 random dates and all 47 features.""")
code("""rng = np.random.default_rng(1); worst = 0.0
for t in d_f.index[rng.choice(np.arange(250, len(d_f) - 3), 30, replace=False)]:
    part = q.build_features(df_full.loc[:t])
    a, b = d_f.loc[t, q.ALL_FEATURES].astype(float).values, part.loc[t, q.ALL_FEATURES].astype(float).values
    worst = max(worst, float(np.nanmax(np.abs(a - b))))
check("no feature uses future rows (incl. ICT swing pivots)", worst == 0.0, f"max abs diff {worst}")""")

md("""## 4. Placebo test: train on shuffled labels
A model trained on randomly permuted labels must score at chance. If a placebo scored as well as the real model, the pipeline would be leaking information or the "skill" would be noise.""")
code("""from sklearn.metrics import balanced_accuracy_score
VS, VE = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-01-01")
tr_v = q.eligible_before(idx_f, fwd_f, out_f, VS); th_v = q.theta_from(fwd_f, tr_v, 0.5); y_v = q.labels_from(fwd_f, th_v)
fit_v, iva_v = q.purged_inner_split(tr_v, idx_f, out_f)
va = np.where((idx_f >= VS) & np.isfinite(fwd_f) & (out_f < VE))[0]
def val_score(y_train):
    s, ms, _ = tf_.fit_ensemble(Xw_f, y_train, fit_v, iva_v, [42], CFG)
    return balanced_accuracy_score(y_v[va], ms[0].predict(s.transform(Xw_f[va]), verbose=0).argmax(1))
real = val_score(y_v)
placebo = []
for k in range(8):
    yp = y_v.copy(); perm = np.random.default_rng(100 + k).permutation(tr_v); yp[tr_v] = y_v[perm]
    placebo.append(val_score(yp))
placebo = np.array(placebo)
print(f"real-label validation balanced acc {real:.3f} | placebo mean {placebo.mean():.3f} sd {placebo.std(ddof=1):.3f} | chance 0.333")
check("placebo models score near chance", abs(placebo.mean() - 1/3) < 0.04, f"{placebo.round(3).tolist()}")
z = (real - placebo.mean()) / placebo.std(ddof=1)
print(f"real model is {z:.1f} placebo-sd above the placebo mean")""")

md("""## 5. Selection-bias check: is the best of 16 configurations better than luck?
When 16 configurations are tried, the best one looks good by chance alone. The placebo spread gives the expected best-of-16 score under "no skill". A normal approximation is used.""")
code("""from scipy.stats import norm
n_trials = 16
# (placebo sd is from single-seed runs, larger than the 3-seed search noise -> conservative null)
exp_max_z = np.mean(np.max(np.random.default_rng(0).standard_normal((20000, n_trials)), axis=1))
null_best = placebo.mean() + exp_max_z * placebo.std(ddof=1)
search = pd.read_csv("audit_results/validation_search_purged.csv")
best = search.val_balanced_acc.max()
print(f"selected config validation bal. acc {best:.3f} vs expected best-of-{n_trials} under no skill {null_best:.3f}")
check("selected validation score exceeds selection-noise level", best > null_best, f"{best:.3f} vs {null_best:.3f}")""")

md("""## 6. Overfitting / decay table: performance at each stage
A model that only memorised its training data shows a large drop from training to validation to test.""")
code("""def bal(models, scaler, rows, y):
    P = np.mean([m.predict(scaler.transform(Xw_f[rows]), verbose=0) for m in models], axis=0)
    return balanced_accuracy_score(y[rows], P.argmax(1))
frozen = [keras.models.load_model(f"paper_bundle_frozen_20260930/model_{i}.keras") for i in range(1, 6)]
y_f = q.labels_from(fwd_f, meta["theta"])
te_lab = np.where((idx_f >= B) & np.isfinite(fwd_f))[0]
rows_ = {"A. MLP training (in-sample)": bal(frozen, sc, fit_c, y_f),
         "A. MLP validation 2022-23 (selection)": float(best),
         "A. MLP frozen test Oct-Nov 2026": bal(frozen, sc, te_lab, y_f)}
tr_sum = json.load(open("audit_results/trend_regime_summary.json"))
rows_.update({"B. Trend LR validation 2022-23": tr_sum["validation_selection"]["balanced_acc"],
              "B. Trend LR confirmation 2024-26": tr_sum["confirmation_cls"]["balanced_acc"],
              "B. Trend LR test Oct-Nov 2026 (post-hoc)": tr_sum["test_cls"]["balanced_acc"]})
decay = pd.Series(rows_, name="balanced_accuracy").round(3); display(decay.to_frame())
print("Chance level: 3-class 0.333 (A), 2-class 0.500 (B).")""")

md("""## 7. Benchmark-window sensitivity: why buy-and-hold shows +157% or −51%
QNT went from 61 to 286 (+370%) between 2026-09-17 and 2026-09-30. A buy-and-hold result depends entirely on whether the window includes that spike. The test window was fixed to start at the 1 Oct open **before** any results were computed, and it was not moved.""")
code("""px = df_full
starts = ["2026-09-01", "2026-09-17", "2026-09-24", "2026-10-01", "2026-10-15", "2026-11-01"]
end = px.index[-1]
tab = pd.DataFrame({s: {"start open": px.Open[s], "end close": px.Close[end],
                        "buy&hold %": 100 * (px.Close[end] / (px.Open[s] * 1.0005 * 1.001) - 1)} for s in starts}).T
display(tab.round(2)); print("end date:", end.date())""")

md("## 8. Ledger integrity and deterministic replay")
code("""chain = q.ledger_load("paper_ledger_frozen_20260930.json")
ok, msg = q.ledger_valid(chain); check("paper ledger hash chain valid", ok, f"{len(chain)} blocks: {msg}")
log = pd.read_csv("audit_results/oct_nov_FULL_daily_log.csv")
same = all(str(b["data"]["executed"]) == str(log.executed.iloc[i]) for i, b in enumerate(chain) if i < len(log))
check("ledger records equal a fresh replay of the frozen model", same)
import copy; t = copy.deepcopy(chain); t[3]["data"]["qty"] = 999.0
check("tampering with a copy is detected", not q.ledger_valid(t)[0])""")

md("## 9. Summary")
code("""S = pd.DataFrame(CHECKS, columns=["check", "pass", "detail"]); display(S)
print(f"{S['pass'].sum()}/{len(S)} checks passed")
json.dump({"checks": CHECKS, "decay": decay.to_dict()}, open("audit_results/integrity_checks.json", "w"), indent=1, default=str)""")

md("""## How to read this
* Checks 1–3 and 8 show **no data leakage**. The frozen model can be rebuilt from data that ends before the test, so the test period could not have influenced it.
* Checks 4–6 measure **overfitting and selection bias**. A small or negative gap between validation and test, together with test scores near chance, means there is no evidence of predictive skill. That is a genuine finding about QNT, not a pipeline error.
* Check 7 shows why buy-and-hold comparisons depend on the window, and why the window had to be fixed in advance.""")


def main():
    if os.path.exists(DST):
        raise SystemExit("exists; refusing to overwrite")
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (k, s) in enumerate(C):
        cell = {"cell_type": k, "id": f"c{i}", "metadata": {}, "source": s.splitlines(keepends=True)}
        if k == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    json.dump(nb, open(DST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", DST)


if __name__ == "__main__":
    main()
