"""COST v2 - pre-registered in AUDIT_NOTES.md section 6d.

  python cost_v2.py select    choose among V1..V5 on 2012-2020 only -> frozen/config_v2.json
  python cost_v2.py holdout   ONE run: v1 Tracks A/B (cost_pipeline) + selected v2 + buy&hold, 2021 -> end
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import cost_pipeline as cp

CANDS = ["V1 SMA200 filter", "V2 SMA200 half", "V3 Vol-target 25%", "V4 Risk overlay HGB", "V5 Risk overlay LR"]
SUBS = {"S1 2012-2015": (2012, 2015), "S2 2016-2020": (2016, 2020)}
RISK_H, RISK_THR = 20, -0.05


def target_risk(d):
    fwd = d.Open.shift(-(1 + RISK_H)) / d.Open.shift(-1) - 1
    out = pd.Series(d.index, index=d.index).shift(-(1 + RISK_H))
    return fwd, (fwd < RISK_THR).astype(float).where(fwd.notna()), out


def risk_model(kind):
    if kind == "HGB":
        return cp.make_model("HGB", 2)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


def risk_probs(d, kind, years):
    fwd, y, out = target_risk(d)
    ps = []
    for Y in years:
        B, E = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        te = d.index[(d.index >= B) & (d.index < E)]
        if len(te) == 0:
            continue
        tr = cp.rows_B(d, out, fwd, hi_excl=B, outcome_before=B)
        assert (out[tr] < B).all()
        m = risk_model(kind).fit(d.loc[tr, cp.FEATS_B], y[tr])
        ps.append(pd.DataFrame({"p_risk": m.predict_proba(d.loc[te, cp.FEATS_B])[:, 1], "y": y[te],
                                "train_risk_share": float(y[tr].mean())}, index=te))
    return pd.concat(ps)


def wser(d, name, idx, probs=None):
    """Target weight on decision dates `idx` (all inputs known at the close of t)."""
    c = d.Close; above = c > c.rolling(200).mean()
    if name.startswith("V1"):
        w = above.astype(float)
    elif name.startswith("V2"):
        w = pd.Series(np.where(above, 1.0, 0.5), index=d.index)
    elif name.startswith("V3"):
        w = (0.25 / d.rv20).clip(upper=1.0)
    else:
        w = pd.Series(np.where(probs.p_risk < 0.5, 1.0, 0.5), index=probs.index)
    w = w.reindex(idx)
    if w.isna().any():
        raise ValueError(f"{name}: missing weights")
    return w.astype(float)


def evaluate(d, idx, probs):
    out = {}
    eq_bh, s_bh = cp.simulate_w(pd.Series(1.0, index=idx), d)
    out["Buy&Hold"] = {**cp.perf(eq_bh), **s_bh}
    eqs = {"Buy&Hold": eq_bh}
    for n in CANDS:
        pr = probs.get(n)
        w = wser(d, n, idx, pr)
        eq, s = cp.simulate_w(w, d)
        out[n] = {**cp.perf(eq), **s}; eqs[n] = eq
    return out, pd.DataFrame(eqs)


def stage_select():
    path = os.path.join(cp.FROZEN, "config_v2.json")
    if os.path.exists(path):
        raise SystemExit("frozen/config_v2.json exists - selection already done, refusing")
    df, d, rep = cp.load()
    years = range(2012, 2021)
    probs = {CANDS[3]: risk_probs(d, "HGB", years), CANDS[4]: risk_probs(d, "LR", years)}
    table, qual = [], []
    for sname, (a, b) in SUBS.items():
        idx = d.index[(d.index >= f"{a}-01-01") & (d.index <= f"{b}-12-31")]
        res, _ = evaluate(d, idx, probs)
        for k, v in res.items():
            table.append({"sub": sname, "strategy": k, **{m: v[m] for m in ("return_%", "cagr_%", "max_dd_%",
                                                                            "sharpe_ann252", "trades")},
                          "fees+slip_usd": v["fees_usd"] + v["slippage_usd"], "exposure_%": v["exposure_%"]})
    t = pd.DataFrame(table)
    t.to_csv(os.path.join(cp.RES, "v2_selection_2012_2020.csv"), index=False)
    for n in CANDS:
        ok, mins = True, []
        for s in SUBS:
            r, bh = t[(t["sub"] == s) & (t.strategy == n)].iloc[0], t[(t["sub"] == s) & (t.strategy == "Buy&Hold")].iloc[0]
            ok &= bool(r["sharpe_ann252"] >= bh["sharpe_ann252"] and r["max_dd_%"] > bh["max_dd_%"])
            mins.append(r["sharpe_ann252"])
        qual.append({"strategy": n, "qualifies": ok, "min_sub_sharpe": float(min(mins))})
    q = pd.DataFrame(qual)
    winners = q[q.qualifies].sort_values("min_sub_sharpe", ascending=False, kind="stable")
    sel = winners.iloc[0].strategy if len(winners) else "Buy&Hold"
    for k in CANDS[3:]:
        p = probs[k]; lab = p.y.notna()
        print(k, "risk base rate 2012-20", round(float(p.y[lab].mean()), 3), "pred risk share",
              round(float((p.p_risk[lab] >= 0.5).mean()), 3))
    cfg = {"selected": sel, "qualification": qual, "rule": "Sharpe>=B&H and maxDD better in S1 and S2; max min-Sharpe",
           "data_sha": rep["COST"]["sha256"], "env": cp.env()}
    cp.jdump(cfg, path)
    print(t.round(3).to_string(index=False)); print(q.to_string(index=False)); print("SELECTED v2:", sel)


def stage_holdout():
    cfg = json.load(open(os.path.join(cp.FROZEN, "config_v2.json")))
    if os.path.exists(os.path.join(cp.FROZEN, "HOLDOUT_LOCK.json")):
        raise SystemExit("Holdout already evaluated - refusing")
    cp.stage_eval("holdout")                        # v1 Tracks A/B; writes the lock first
    df, d, rep = cp.load()
    years = range(cp.HOLD_FIRST, d.index.max().year + 1)
    idx = d.index[d.index >= f"{cp.HOLD_FIRST}-01-01"]
    probs = {CANDS[3]: risk_probs(d, "HGB", years), CANDS[4]: risk_probs(d, "LR", years)}
    res, eqs = evaluate(d, idx, probs)
    eqs.to_csv(os.path.join(cp.RES, "v2_holdout_equity.csv"))
    for k in CANDS[3:]:
        probs[k].to_csv(os.path.join(cp.RES, f"v2_holdout_{k.split()[0]}_risk_probs.csv"))
    sel = cfg["selected"]
    out = {"selected_v2": sel, "selected_result": res[sel], "Buy&Hold": res["Buy&Hold"],
           "not_selected_info_only": {k: v for k, v in res.items() if k not in (sel, "Buy&Hold")},
           "pending_forward_weight": {"decision_date": str(idx[-1].date()),
                                      "selected_weight": None if sel == "Buy&Hold" else
                                      float(wser(d, sel, idx, probs.get(sel)).iloc[-1])}}
    cp.jdump(out, os.path.join(cp.RES, "summary_holdout_v2.json"))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"select": stage_select, "holdout": stage_holdout}.get(st, lambda: (_ for _ in ()).throw(SystemExit(__doc__)))()
