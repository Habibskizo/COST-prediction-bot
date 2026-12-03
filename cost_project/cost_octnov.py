"""COST review-window test: USD 1M on 2026-10-01 -> 2026-11-30 (user request 2026-11-21, AUDIT_NOTES §6l).

    python cost_octnov.py run      ONE run; writes frozen/OCTNOV_LOCK.json first and refuses to run twice.

Design (decided before any result of this run was seen):
  * Everything with outcome before 2026-10-01 is training/validation; the test is 2026-10-01 .. 2026-11-30.
  * Hyperparameters are the FROZEN configs (frozen/config_A.json, config_B.json, chosen on 2012-2015). Nothing is tuned.
  * Both models are refit ONCE at the boundary B = 2026-10-01 with the same code as the yearly walk-forward
    (purging by outcome date, purged inner 85/15 early-stopping split, RobustScaler/theta/ATR fitted on training rows).
  * Fresh portfolio: USD 1,000,000 cash on 2026-10-01; same costs, sizing, stops and next-open execution.
  * Data currently end 2026-11-20; later November sessions are forward days, appended only when real data exist.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import cost_pipeline as cp

q = cp.q
B = pd.Timestamp("2026-10-01"); E_EXCL = pd.Timestamp("2026-12-01")
LOCK = os.path.join(cp.FROZEN, "OCTNOV_LOCK.json")
P = lambda name: os.path.join(cp.RES, f"octnov_{name}")


def run_A_window(d, cfg, end=None):
    """end: exclusive end of the prediction rows (default E_EXCL = review window). Training rows depend only on B."""
    lb = cfg["lookback"]; mc = {k: cfg[k] for k in ("dropout", "l2", "lr")}
    Xw, idx, fwd, out = q.windowed(d, cp.FEATS_A, lb)
    te = np.where((idx >= B) & (idx < (end or E_EXCL)))[0]
    tr = q.eligible_before(idx, fwd, out, B)
    assert (out[tr] < B).all(), "purging violated"
    theta = q.theta_from(fwd, tr, cp.THETA_MULT); y = q.labels_from(fwd, theta)
    fit, iva = q.purged_inner_split(tr, idx, out)
    ae = float(d.loc[d.index < B, "atr_pct"].quantile(0.95))
    sc, models, ep = cp.fit_ensemble(Xw, y, fit, iva, [cp.SEED + s for s in range(5)], mc)
    Pr = cp.predict_ens(sc, models, Xw[te])
    lab = np.where(np.isfinite(fwd[te]), y[te], -1)
    pred = pd.DataFrame({"p_sell": Pr[:, 0], "p_hold": Pr[:, 1], "p_buy": Pr[:, 2], "fwd_ret": fwd[te], "label": lab,
                         "theta": theta, "atr_extreme": ae, "train_majority": int(np.bincount(y[tr]).argmax())}, index=idx[te])
    refit = {"boundary": str(B.date()), "train_rows": len(tr), "fit_rows": len(fit), "inner_val_rows": len(iva),
             "last_train_outcome": str(out[tr].max().date()), "theta": theta, "atr_extreme": ae,
             "class_counts_SHB": np.bincount(y[tr], minlength=3).tolist(), "epochs": ep}
    return pred, refit


def run_B_window(d, cfg, end=None):
    fwd, y, out = cp.target_B(d, cfg["H"])
    te = d.index[(d.index >= B) & (d.index < (end or E_EXCL))]
    tr = cp.rows_B(d, out, fwd, hi_excl=B, outcome_before=B)
    assert (out[tr] < B).all(), "purging violated"
    m = cp.make_model(cfg["model"], cfg["param"]).fit(d.loc[tr, cp.FEATS_B], y[tr])
    pred = pd.DataFrame({"p_up": m.predict_proba(d.loc[te, cp.FEATS_B])[:, 1], "y": y[te], "fwd": fwd[te],
                         "train_up_share": float(y[tr].mean())}, index=te)
    return pred, {"boundary": str(B.date()), "train_rows": len(tr), "last_train_outcome": str(out[tr].max().date())}


def stage_run():
    if os.path.exists(LOCK):
        raise SystemExit("OCTNOV_LOCK.json exists - the review-window test was already run; refusing")
    cfgA = json.load(open(os.path.join(cp.FROZEN, "config_A.json")))
    cfgB = json.load(open(os.path.join(cp.FROZEN, "config_B.json")))
    df, d, rep = cp.load()
    cp.jdump({"window": [str(B.date()), str((E_EXCL - pd.Timedelta(days=1)).date())], "initial_usd": cp.INITIAL,
              "configs": {"A": {k: cfgA[k] for k in ("lookback", "dropout", "l2", "lr")},
                          "B": {k: cfgB[k] for k in ("H", "model", "param")}},
              "data_sha": rep["COST"]["sha256"], "data_end": str(d.index.max().date()),
              "run_started": time.strftime("%Y-%m-%dT%H:%M:%S")}, LOCK)
    t0 = time.time()
    pA, refA = run_A_window(d, cfgA); pB, refB = run_B_window(d, cfgB)
    pA.to_csv(P("A_predictions.csv")); pB.to_csv(P("B_predictions.csv"))

    eqs, out = {}, {}
    for mode in ("FULL", "NN", "AMD"):
        eq, log, s = q.simulate(pA, d, atr_extreme=np.nan, mode=mode)
        out[f"Track A {mode}"] = {**cp.perf(eq), **s}; eqs[f"Track A {mode}"] = eq
        if mode == "FULL":
            out["Track A FULL"]["exposure_%"] = float(100 * (log.units > 0).mean())
            log.to_csv(P("A_FULL_daily_log.csv"), index=False)
    bh = q.buy_hold(eqs["Track A FULL"].index, d, cp.INITIAL, cp.FEE, cp.SLIP)
    out["Buy&Hold"] = cp.perf(bh); eqs["Buy&Hold"] = bh

    idx = pB.index; volw = (cp.VOL_TARGET / d.rv20).clip(upper=1.0)
    cc = d.Close; hi, lo = d.High.rolling(20).max().shift(1), d.Low.rolling(10).min().shift(1); don, posn = [], 0.0
    for t in d.index:
        posn = 1.0 if cc[t] > hi[t] else (0.0 if cc[t] < lo[t] else posn); don.append(posn)
    ws = {"Track B": ((pB.p_up > cp.P_THR).astype(float) * volw.reindex(idx)).fillna(0.0),
          "Donchian 20/10": pd.Series(don, index=d.index).reindex(idx),
          "SMA50 vol-target": ((cc > cc.rolling(50).mean()).astype(float) * volw).reindex(idx)}
    for k, w in ws.items():
        eq, s = cp.simulate_w(w, d); out[k] = {**cp.perf(eq), **s}; eqs[k] = eq
    pd.DataFrame(eqs).to_csv(P("equity.csv"))

    rng = np.random.default_rng(0); PP = pA[["p_sell", "p_hold", "p_buy"]].values; shuf = []
    for _ in range(200):
        ps = pA.copy(); ps[["p_sell", "p_hold", "p_buy"]] = PP[rng.permutation(len(PP))]
        shuf.append(q.simulate(ps, d, atr_extreme=np.nan, mode="FULL")[0].iloc[-1])
    shuf = np.array(shuf)
    out["Track A FULL shuffled"] = {"runs": 200, "median_final_usd": float(np.median(shuf)),
                                    "p5": float(np.percentile(shuf, 5)), "p95": float(np.percentile(shuf, 95)),
                                    "share_real_beats": float((eqs["Track A FULL"].iloc[-1] > shuf).mean()),
                                    "share_real_ties": float((eqs["Track A FULL"].iloc[-1] == shuf).mean())}
    labB = pB.y.notna()
    summ = {"window": "review_2026-10-01_2026-11-30", "decisions": [str(pA.index[0].date()), str(pA.index[-1].date())],
            "data_end": str(d.index.max().date()), "initial_usd": cp.INITIAL,
            "refit_A": refA, "refit_B": refB, "portfolio": out,
            "classification": {"trackA": cp.cls_A(pA), "trackB": cp.cls_B(pB.y[labB], pB.p_up[labB], np.array([pB.train_up_share.iloc[0] >= 0.5]))},
            "pending_forward_signal": {"decision_date": str(pA.index[-1].date()),
                                       "A_probs_SHB": pA.iloc[-1][["p_sell", "p_hold", "p_buy"]].round(4).tolist(),
                                       "B_p_up": round(float(pB.p_up.iloc[-1]), 4)},
            "env": cp.env(), "data_sha": rep["COST"]["sha256"], "runtime_s": round(time.time() - t0)}
    cp.jdump(summ, P("summary.json"))
    print(json.dumps({k: {m: v.get(m) for m in ("final_usd", "return_%", "max_dd_%", "sharpe_ann252", "trades", "closed_trades")}
                      for k, v in out.items() if "shuffled" not in k}, indent=1, default=str))
    print("shuffle:", out["Track A FULL shuffled"])
    print("A refit:", refA); print("B refit:", refB)
    print("A acc", summ["classification"]["trackA"]["accuracy"], "B acc", summ["classification"]["trackB"]["accuracy"])


def stage_v2log():
    """Headline strategy for the review window = the PRE-REGISTERED v2 selection (frozen/config_v2.json, chosen on
    2012-2020): Buy&Hold, target weight 1.0, executed with cost_pipeline.simulate_w exactly as in the v2 evaluation.
    Deterministic (no model, no tuning). Writes the per-session decision log used by blockchain_ledger.json."""
    sel = json.load(open(os.path.join(cp.FROZEN, "config_v2.json")))["selected"]
    if sel != "Buy&Hold":
        raise SystemExit(f"v2 selection is {sel}, not Buy&Hold - this stage only implements Buy&Hold")
    if os.path.exists(P("v2_daily_log.csv")):
        raise SystemExit("octnov_v2_daily_log.csv exists; refusing to overwrite")
    df, d, rep = cp.load()
    pA = pd.read_csv(P("A_predictions.csv"), index_col=0, parse_dates=True)
    pB = pd.read_csv(P("B_predictions.csv"), index_col=0, parse_dates=True)
    idx = pA.index; w = pd.Series(1.0, index=idx)
    eq, s = cp.simulate_w(w, d)
    rows, cash, units = [], cp.INITIAL, 0.0
    for t in idx:
        pos = d.index.get_loc(t)
        if pos + 1 >= len(d):
            break                                            # no next open yet -> pending, not a decision record
        nxt = d.index[pos + 1]; o = float(d.Open.iloc[pos + 1]); before = cash + units * o
        if units == 0:
            price = o * (1 + cp.SLIP); qty = cash / (price * (1 + cp.FEE))
            cash -= qty * price * (1 + cp.FEE); units += qty; act, px_ = "BUY", price
        else:
            act, qty, px_ = "HOLD", 0.0, o
        rows.append({"decision_date": t, "fill_date": nxt, "action": act, "quantity": qty, "price": px_,
                     "units": units, "cash": cash, "portfolio_before": before if act == "HOLD" else cp.INITIAL,
                     "portfolio_after": cash + units * float(d.Close.iloc[pos + 1]),
                     "trackA_p_sell": pA.p_sell[t], "trackA_p_hold": pA.p_hold[t], "trackA_p_buy": pA.p_buy[t],
                     "trackB_p_up": pB.p_up[t]})
    log = pd.DataFrame(rows)
    assert np.allclose(log.portfolio_after.values, eq.iloc[1:].values, rtol=1e-12), "log does not match simulate_w"
    log.to_csv(P("v2_daily_log.csv"), index=False); eq.to_csv(P("v2_equity.csv"), header=["v2 Buy&Hold"])
    out = {**cp.perf(eq), **s}
    cp.jdump({"strategy": "v2 selected: Buy&Hold", "rule": "target weight 1.0 (frozen/config_v2.json)",
              "result": out, "decisions": len(log), "data_sha": rep["COST"]["sha256"]}, P("v2_summary.json"))
    print(json.dumps(out, indent=1, default=str)); print(log.action.value_counts().to_dict())


if __name__ == "__main__":
    {"run": stage_run, "v2log": stage_v2log}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: (_ for _ in ()).throw(SystemExit(__doc__)))()
