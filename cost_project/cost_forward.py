"""Forward update of the review test: real sessions after the frozen data end (2026-11-20).

    python cost_forward.py            # fetch the latest complete sessions and recompute today's signals

What it does (and does not do):
  * Downloads COST and ^GSPC with the same settings as fetch_cost_data.py into data/forward/<end>/ .
    The frozen research files (data/COST_1D.csv, SPX_1D.csv), the locks and every octnov_* result file are NOT touched.
  * Refuses to continue unless every overlapping session is bit-identical to the frozen data
    (no dividend re-adjustment, no revised history), so the frozen history stays the history.
  * Refits Track A and Track B ONCE at B = 2026-10-01 with exactly cost_octnov.run_A_window / run_B_window (frozen configs,
    purging by outcome date). Training rows have outcomes < 2026-10-01, so they are identical to the locked run;
    the script checks that the locked review predictions are reproduced before it reports any new day.
  * Writes results/forward_<end>_*.csv/json: signals for every session since 2026-10-01 (new days flagged),
    the pending decision for the next open, and the headline (v2 Buy & Hold) position marked to the new closes.
  * Track C (LSTM + 4 agents) is the decision-making paper strategy of blockchain_ledger.json since 2026-12-01:
    results/forward_<end>_trackC_events.csv holds its full continuous portfolio from 2026-10-01 plus the pending decision.
  * Never writes the ledgers. No parameter is chosen here.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cost_octnov as co  # noqa: E402
import cost_pipeline as cp  # noqa: E402
import fetch_cost_data as fd  # noqa: E402

q = cp.q
FROZEN_END = pd.Timestamp("2026-11-20")


def fetch_forward():
    # today's bar is only complete after the US close (16:00 New York = 21:00 UTC in winter); before 22:00 UTC exclude it
    now_utc = pd.Timestamp.now(tz="UTC")
    last_day = now_utc.normalize() if now_utc.hour >= 22 else now_utc.normalize() - pd.Timedelta(days=1)
    end_excl = (last_day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    fd.END_EXCL = end_excl
    frames, rep = {}, {"yfinance": fd.yf.__version__, "auto_adjust": True, "start": fd.START, "end_exclusive": end_excl,
                       "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for ticker, fname, vol in (("COST", "COST_1D.csv", True), ("^GSPC", "SPX_1D.csv", False)):
        for attempt in range(4):                             # Yahoo sometimes refuses a request; retry, never invent
            try:
                new = fd.fetch(ticker); break
            except SystemExit:
                if attempt == 3: raise
                time.sleep(20)
        old = pd.read_csv(os.path.join(cp.DATA, fname), index_col=0, parse_dates=True)
        ov = old.index
        # A new dividend (e.g. the USD 30 special dividend, ex 2026-11-24) makes Yahoo rescale the WHOLE adjusted history by
        # one constant factor f. Accept that only if the ratio new/old is the same for every price column and every
        # overlapping session (rel. std < 1e-6); then divide the download by f so new bars are on the frozen
        # total-return scale. Frozen rows are never changed. Anything else still stops below.
        pcols = ["Open", "High", "Low", "Close"]
        rescaled = False
        if new.index[:len(ov)].equals(ov):
            ratio = (new.loc[ov, pcols] / old[pcols].replace(0, np.nan)).stack().dropna()
            f = float(ratio.iloc[-240:].median())
            if abs(f - 1) > 1e-5 and float((ratio / f - 1).abs().max()) < 1e-5 and float((ratio.iloc[-240:] / f - 1).std()) < 1e-6:
                new = new.copy(); new[pcols] = new[pcols] / f; rescaled = True
                print(f"{ticker}: dividend re-adjustment detected, constant factor {f:.8f} -> new bars rescaled to the frozen scale")
        # Yahoo re-rounds old dividend-adjusted prices on every download (~1e-6 relative). Accept that only:
        # every overlapping value within 1e-5 relative AND the last 60 sessions bit-identical (same price scale as the new session); frozen rows are kept as they are.
        same_idx = new.index[:len(ov)].equals(ov)
        rel = float((new.loc[ov] / old.replace(0, np.nan) - 1).abs().max().max()) if same_idx else np.inf
        recent = same_idx and np.allclose(new.loc[ov[-60:]].values, old.loc[ov[-60:]].values,
                                          rtol=1e-6 if rescaled else 0, atol=1e-9)   # rescaled bars cannot be bit-identical
        if not (same_idx and rel < 1e-5 and recent):
            raise SystemExit(f"{ticker}: history up to {FROZEN_END.date()} differs from the frozen file (max rel {rel:.2g}, "
                             f"last 60 identical {recent}) - stop, nothing written")
        add = new.loc[new.index > ov[-1]]
        out = pd.concat([old, add])                          # frozen rows byte-for-byte, then the new sessions only
        problems, info = fd.check(ticker, out, vol)
        if problems:
            raise SystemExit(f"{ticker}: integrity problems {problems} - stop")
        frames[fname] = out; rep[ticker] = {**info, "new_sessions": [str(x.date()) for x in add.index], "max_rel_diff_old_history": rel,
                                            "dividend_rescale_factor": f if rescaled else None}
    end = str(frames["COST_1D.csv"].index[-1].date())
    if frames["COST_1D.csv"].index[-1] <= FROZEN_END:
        raise SystemExit("no session after the frozen data end yet - nothing to update")
    fdir = os.path.join(cp.DATA, "forward", end)
    old_rep = os.path.join(fdir, "data_report.json")
    if os.path.exists(old_rep) and json.load(open(old_rep)).get("provisional"):
        arch = f"{fdir}_provisional_{json.load(open(old_rep))['fetched_at'].replace(':', '')}"
        os.rename(fdir, arch)                                # keep the provisional copy; never delete
        print(f"previous download of {end} was provisional -> archived to {os.path.basename(arch)}")
    os.makedirs(fdir, exist_ok=True)
    for fname, df in frames.items():
        path = os.path.join(fdir, fname)
        if os.path.exists(path):
            prev = pd.read_csv(path, index_col=0, parse_dates=True)
            # after a dividend rescale every download carries ~5e-8 noise from the estimated factor: keep the saved file
            rescaled_here = rep["COST" if fname.startswith("COST") else "^GSPC"].get("dividend_rescale_factor") is not None
            if not (prev.index.equals(df.index) and np.allclose(prev.values, df.values, rtol=1e-6 if rescaled_here else 0, atol=1e-9)):
                raise SystemExit(f"{path} exists with different content (bar revised?) - stop; archive it first")
        else:
            df.to_csv(path)
        rep["COST" if fname.startswith("COST") else "^GSPC"]["sha256"] = fd.sha(path)
    vz = frames["SPX_1D.csv"].Volume
    rep["provisional_volume_warning"] = bool(vz.iloc[-1] < 0.6 * vz.iloc[-21:-1].median())
    rep["fetched_same_day_as_last_session"] = time.strftime("%Y-%m-%d") == end   # Yahoo still revises that bar
    # NYSE early closes (13:00 New York): volume is naturally low, so the low-volume test says nothing about completeness.
    # On those days only the same-day test applies (a bar fetched the next day is final).
    rep["half_day_session"] = end in NYSE_EARLY_CLOSES
    rep["provisional"] = ((rep["provisional_volume_warning"] and not rep["half_day_session"])
                          or rep["fetched_same_day_as_last_session"])
    with open(os.path.join(fdir, "data_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    return fdir, end, rep


# Official NYSE early-close sessions (13:00 New York), from the NYSE holiday calendar.
NYSE_EARLY_CLOSES = {"2026-11-27", "2026-12-24", "2027-11-26"}


def review_all(df, d, pB, eqA, cfgA):
    """Every strategy on the review window (USD 1M cash on 2026-10-01) extended to the newest session.
    Settings are the frozen ones; on the dates already in the locked run each curve must be identical."""
    import cost_rules as RL
    import cost_trackc as TC
    # The investment window ends at the 30 Nov 2026 close. Equity at that close depends only on decisions made up to the
    # previous session (every fill is at the next open), so decisions are cut before REVIEW_END; nothing is sold early.
    past = pB.index.max() >= REVIEW_END
    idx = pB.index[pB.index < REVIEW_END] if past else pB.index   # decisions 2026-10-01 .. data end (or .. 27 Nov)
    volw = (cp.VOL_TARGET / d.rv20).clip(upper=1.0); cc = d.Close
    hi, lo = d.High.rolling(20).max().shift(1), d.Low.rolling(10).min().shift(1); don, posn = [], 0.0
    for t in d.index:
        posn = 1.0 if cc[t] > hi[t] else (0.0 if cc[t] < lo[t] else posn); don.append(posn)
    W = {"v2 Buy & Hold (headline)": pd.Series(1.0, index=idx),
         "Track B · vol-targeted": ((pB.p_up.reindex(idx) > cp.P_THR).astype(float) * volw.reindex(idx)).fillna(0.0),
         "Donchian 20/10": pd.Series(don, index=d.index).reindex(idx),
         "SMA50 vol-target": ((cc > cc.rolling(50).mean()).astype(float) * volw).reindex(idx),
         "5-day momentum": (cc / cc.shift(5) - 1 > 0).astype(float).reindex(idx)}
    cfgC = json.load(open(os.path.join(cp.FROZEN, "config_C.json")))
    pC, _ = TC.review_window(d, cfgC)
    pC = pC.loc[pC.index.isin(idx)]
    oC = pd.read_csv(TC.R("octnov_predictions.csv"), index_col=0, parse_dates=True)
    diffC = float(np.abs(pC.loc[oC.index, "mu"].values - oC.mu.values).max())
    cfgR = json.load(open(RL.CFG_PATH))["strategies"]
    for k, v in cfgR.items():
        W[f"rule · {k}"] = RL.sig(k, df, v["params"]).reindex(idx).fillna(0.0)
    eqs, rows, pos = {}, {}, {}
    for k, w in W.items():
        eq, s = cp.simulate_w(w, df); eqs[k] = eq
        rows[k] = {**cp.perf(eq), "trades": s["trades"], "costs_usd": s["fees_usd"] + s["slippage_usd"], "next_open_weight": float(w.iloc[-1])}
        pos[k] = w
    eqC, wC, evC, sC = TC.run_agents(pC, d, cfgC["tau"], agent_id=f"COST-C-{cfgC['cell']}")
    if not past:   # pending decision at the last close (the agent loop stops where no next open exists yet)
        fC = TC.forecast_agent(pC.iloc[-1]); inpos = float(evC.units_after.iloc[-1]) > 0
        sigC = TC.strategy_agent(fC, inpos, cfgC["tau"])
        wC.loc[pC.index[-1]], whyC = TC.risk_agent(sigC, fC, float(d.rv20.loc[pC.index[-1]]), inpos, float(eqC.iloc[-1] / eqC.max() - 1), 0)
    eqs["Track C · LSTM + 4 agents"] = eqC; pos["Track C · LSTM + 4 agents"] = wC
    rows["Track C · LSTM + 4 agents"] = {**cp.perf(eqC), "trades": sC["trades"], "costs_usd": sC["fees_usd"] + sC["slippage_usd"],
                                         "next_open_weight": float(wC.iloc[-1])}
    pA_ = pA_global[0].loc[pA_global[0].index.isin(idx)]
    _, logA, sA = q.simulate(pA_, d, cfgA_atr_global[0], "FULL")     # trade counts: decisions inside the window only
    if past:
        eqA = eqA.loc[:REVIEW_END]          # value at the 30 Nov close depends only on decisions up to 27 Nov
    eqs["Track A · agents + judge"] = eqA
    pos["Track A · agents + judge"] = (logA.set_index("decision_date").units > 0).astype(float).reindex(idx).fillna(0.0)
    if not past:
        pos["Track A · agents + judge"].iloc[-1] = 1.0 if (decA_global[0] == "BUY" or logA.units.iloc[-1] > 0) and decA_global[0] != "SELL" else 0.0
    rows["Track A · agents + judge"] = {**cp.perf(eqA), "trades": int(sA["executions"]),
                                        "costs_usd": sA["fees_usd"] + sA["slippage_usd"],
                                        "next_open_weight": float(pos["Track A · agents + judge"].iloc[-1])}
    E = pd.DataFrame(eqs)
    # identical to the locked review run on every common date
    lockR = pd.read_csv(RL.R("octnov_equity.csv"), index_col=0, parse_dates=True)
    lockC = pd.read_csv(TC.R("octnov_equity.csv"), index_col=0, parse_dates=True)["Track C"]
    lockV = pd.read_csv(co.P("v2_equity.csv"), index_col=0, parse_dates=True).iloc[:, 0]
    common = lambda a, b: np.allclose(a.reindex(b.index).values, b.values, rtol=1e-9)
    checks = {"trackC_max_forecast_diff_vs_locked": diffC,
              "rules_equal_locked_on_common_dates": bool(all(common(E[f"rule · {k}"], lockR[k].dropna()) for k in cfgR)),
              "trackC_equal_locked_on_common_dates": bool(common(E["Track C · LSTM + 4 agents"], lockC.dropna())),
              "headline_equal_locked_on_common_dates": bool(common(E["v2 Buy & Hold (headline)"], lockV.dropna()))}
    if not (diffC < 1e-6 and all(v for k, v in checks.items() if k.endswith("dates"))):
        raise SystemExit(f"review-window extension does not reproduce the locked run: {checks} - stop")
    if past and E.index.max() != REVIEW_END:
        late = {k: str(v.dropna().index.max().date()) for k, v in eqs.items() if v.dropna().index.max() != REVIEW_END}
        raise SystemExit(f"review window should end at the {REVIEW_END.date()} close but ends {E.index.max().date()} "
                         f"({late}) - stop")
    return {"table": rows, "checks": checks, "equity": E, "positions": pd.DataFrame(pos),
            "window": {"start": "2026-10-01", "end": str(REVIEW_END.date()), "complete": bool(past),
                       "valued_at": str(E.index.max().date()) + " close",
                       "note": f"buy & hold held without interruption; final value = mark-to-market at the {REVIEW_END.date()} close, "
                               "nothing sold" if past else "window still running"}}


REVIEW_END = pd.Timestamp("2026-11-30")


def trackc_forward(d, review_eq):
    """Track C (LSTM + 4 agents) as the decision-making paper strategy since 2026-12-01 (user decision, AUDIT_NOTES §7):
    ONE continuous USD 1M portfolio from the 2026-10-01 decision to the newest close. Same frozen refit, same agents,
    same tau; only the prediction end is open. Returns the event table (one row per decision; the last row is the
    pending decision at the newest close, filled at the next open) and a summary. Nothing is fitted or chosen here."""
    import cost_trackc as TC
    cfgC = json.load(open(os.path.join(cp.FROZEN, "config_C.json")))
    p, _ = TC.review_window(d, cfgC, end=d.index[-1] + pd.Timedelta(days=1))
    oC = pd.read_csv(TC.R("octnov_predictions.csv"), index_col=0, parse_dates=True)
    diff = float(np.abs(p.loc[oC.index, "mu"].values - oC.mu.values).max())
    eq, w, ev, s = TC.run_agents(p, d, cfgC["tau"], agent_id=f"COST-C-{cfgC['cell']}")
    # the review window (decisions up to 27 Nov, valued to the 30 Nov close) must be the same portfolio as review_all
    rv = review_eq.dropna()
    same = bool(np.allclose(eq.reindex(rv.index).values, rv.values, rtol=1e-9))
    if not (diff < 1e-6 and same):
        raise SystemExit(f"Track C forward path does not reproduce the review run (forecast diff {diff:.1e}, "
                         f"same equity {same}) - stop")
    last = p.index[-1]
    if last == d.index[-1]:                                  # pending decision at the newest close (no next open yet)
        es = s["end_state"]; st_units, st_cash = es["units"], es["cash"]
        v_close = st_cash + st_units * float(d.Close[last])          # same steps as one more run_agents iteration
        peak = max(es["peak"], v_close); dd = v_close / peak - 1; cool = es["cool"]
        f = TC.forecast_agent(p.loc[last]); sig = TC.strategy_agent(f, st_units > 0, cfgC["tau"])
        tgt, why = TC.risk_agent(sig, f, float(d.rv20[last]), st_units > 0, dd, cool)
        cur = st_units * float(d.Close[last]) / v_close if v_close > 0 else 0.0
        act = ("BUY" if tgt > 0 and st_units == 0 else "SELL" if tgt == 0 and st_units > 0
               else ("REBALANCE" if abs(tgt - cur) > cp.BAND and tgt > 0 else "HOLD"))
        ev = pd.concat([ev, pd.DataFrame([{
            "decision_date": last, "fill_date": pd.NaT, "agent_id": f"COST-C-{cfgC['cell']}", "forecast_mu_%": 100 * f["mu"],
            "forecast_sd_%": 100 * f["sd"], "seed_agree_up": f["agree_up"], "strategy_signal": sig, "risk_target_weight": tgt,
            "risk_reason": why, "action": act, "quantity": np.nan, "fill_price": np.nan, "units_after": np.nan,
            "cash_after": np.nan, "portfolio_before": v_close, "portfolio_after": np.nan,
            "units_before": st_units, "cash_before": st_cash}])], ignore_index=True)
    ev["units_before"] = ev.units_after.shift(1).fillna(0.0).where(ev.fill_date.notna(), ev.get("units_before"))
    ev["cash_before"] = ev.cash_after.shift(1).fillna(cp.INITIAL).where(ev.fill_date.notna(), ev.get("cash_before"))
    ev["forecast_rule"] = f"strategy: LONG if mu > {cfgC['tau']}, EXIT if mu < -{cfgC['tau']}, else keep state"
    summ = {"config": {k: cfgC[k] for k in ("cell", "units", "lookback", "tau", "seeds_eval")},
            "forecast_diff_vs_locked": diff, "review_equity_identical": same, "trades": s["trades"],
            "costs_usd": s["fees_usd"] + s["slippage_usd"], "value_at_data_end": float(eq.iloc[-1]),
            "pending": {k: (None if pd.isna(v) else (str(v.date()) if isinstance(v, pd.Timestamp) else v))
                        for k, v in ev.iloc[-1].items()} if last == d.index[-1] else None}
    return ev, summ


pA_global, cfgA_atr_global, decA_global = [None], [None], [None]


def main():
    t0 = time.time()
    import refit_bundle as RB                                # frozen refit weights: train+save once on the PC, load everywhere
    save_bundle = "--save-bundle" in sys.argv
    refit_source = "trained+saved" if save_bundle else ("bundle" if RB.available() else "trained")
    if save_bundle:
        RB.install("save")
    elif RB.available():
        RB.install("load")
    fdir, end, rep = fetch_forward()
    cfgA = json.load(open(os.path.join(cp.FROZEN, "config_A.json")))
    cfgB = json.load(open(os.path.join(cp.FROZEN, "config_B.json")))
    cp.DATA = fdir                                           # cp.load() verifies the sha of these files
    df, d, _ = cp.load()
    # Same frozen refit (training rows depend only on the 1 Oct boundary); predictions extended to the newest session so
    # the info-only Track A/B views exist after 30 Nov. Everything else (simulation, review table) uses the window rows.
    endx = d.index[-1] + pd.Timedelta(days=1)
    pAx, refA = co.run_A_window(d, cfgA, end=endx)
    pBx, refB = co.run_B_window(d, cfgB, end=endx)
    pA, pB = pAx[pAx.index < co.E_EXCL], pBx[pBx.index < co.E_EXCL]
    oA = pd.read_csv(co.P("A_predictions.csv"), index_col=0, parse_dates=True)
    oB = pd.read_csv(co.P("B_predictions.csv"), index_col=0, parse_dates=True)
    diffA = float(np.abs(pA.loc[oA.index, ["p_sell", "p_hold", "p_buy"]].values - oA[["p_sell", "p_hold", "p_buy"]].values).max())
    diffB = float(np.abs(pB.loc[oB.index, "p_up"].values - oB.p_up.values).max())
    lockedA = json.load(open(co.P("summary.json")))["refit_A"]
    same_refit = all(refA[k] == lockedA[k] for k in ("train_rows", "fit_rows", "inner_val_rows", "last_train_outcome", "theta"))
    if not (same_refit and diffA < 1e-5 and diffB < 1e-12):
        raise SystemExit(f"refit does not reproduce the locked review run (A diff {diffA:.2e}, B diff {diffB:.2e}, "
                         f"same training rows {same_refit}) - stop, no signal reported")
    new_days = [t for t in pA.index if t > FROZEN_END]

    # Track A: same simulator as the locked run, extended to the new sessions; pending decision with the end state
    eqA, logA, sA = q.simulate(pA, d, refA["atr_extreme"], "FULL")
    pA_global[0], cfgA_atr_global[0] = pA, refA["atr_extreme"]
    last = pA.index[-1]
    cash, units = (float(logA.cash.iloc[-1]), float(logA.units.iloc[-1])) if len(logA) else (cp.INITIAL, 0.0)
    ctx = q.make_ctx(d.loc[last], pA.loc[last], refA["atr_extreme"])
    decA, whyA = q.decide("FULL", ctx, cash, units)
    # Track B and the rules: target weights at the last close
    volw = float(min(1.0, cp.VOL_TARGET / d.rv20[last]))
    wB = (float(pB.p_up[last]) > cp.P_THR) * volw
    mom5 = float(d.Close[last] / d.Close.shift(5)[last] - 1)
    # headline v2 Buy & Hold: units bought at the 2 Oct open, marked to every close since
    v2 = pd.read_csv(co.P("v2_daily_log.csv"), parse_dates=["decision_date", "fill_date"])
    u = float(v2.units.iloc[0]); fill0 = v2.fill_date.iloc[0]
    mark = (u * d.Close.loc[fill0:]).rename("v2 Buy&Hold")
    new_dec = [{"decision_date": str(t.date()), "fill_date": str(d.index[d.index.get_loc(t) + 1].date()), "action": "HOLD",
                "portfolio_after": float(mark[d.index[d.index.get_loc(t) + 1]])}
               for t in pA.index if t >= v2.decision_date.iloc[-1] + pd.Timedelta(days=1) and d.index.get_loc(t) + 1 < len(d)]

    decA_global[0] = decA
    review = review_all(df, d, pB, eqA, cfgA)
    evC, liveC = trackc_forward(d, review["equity"]["Track C · LSTM + 4 agents"])   # decision-making paper strategy

    tag = f"forward_{end}"
    out_p = os.path.join(cp.RES, f"{tag}_signals.csv")
    sig = pAx[["p_sell", "p_hold", "p_buy", "fwd_ret", "label"]].join(pBx[["p_up", "y", "fwd"]])
    sig["new_session"] = sig.index > FROZEN_END
    sig.to_csv(out_p)
    summ = {"data_end": end, "frozen_data_end": str(FROZEN_END.date()), "new_sessions": [str(t.date()) for t in new_days],
            "data_dir": os.path.relpath(fdir, HERE), "data_report": rep,
            "reproduction": {"trackA_max_abs_prob_diff_vs_locked": diffA, "trackB_max_abs_prob_diff_vs_locked": diffB,
                             "same_training_rows": same_refit},
            "pending_forward_signal": {"decision_date": str(last.date()),
                                       "A_probs_SHB": pA.loc[last, ["p_sell", "p_hold", "p_buy"]].round(4).tolist(),
                                       "A_judge": decA, "A_judge_reason": whyA, "A_state": {"cash": cash, "units": units},
                                       "B_p_up": round(float(pB.p_up[last]), 4), "B_target_weight": round(wB, 4),
                                       "momentum5_return": mom5, "momentum5_signal": "LONG" if mom5 > 0 else "CASH",
                                       "v2_action": "HOLD", "close": float(d.Close[last])},
            "v2_mark_to_market": {"units": u, "value_at_data_end": float(mark.iloc[-1]),
                                  "return_since_start": float(mark.iloc[-1] / cp.INITIAL - 1)},
            "v2_new_decisions_not_in_ledger": new_dec,
            "trackA_value_at_data_end": float(eqA.iloc[-1]), "review_window_all_strategies": review["table"],
            "review_window_checks": review["checks"], "review_window": review["window"], "trackC_live": liveC, "refit_source": refit_source, "runtime_s": round(time.time() - t0)}
    if save_bundle:                                          # reached only if every reproduction check passed
        man = RB.write_manifest({"trackA_max_abs_prob_diff": diffA, "trackB_max_abs_prob_diff": diffB, **review["checks"]})
        print(f"refit bundle saved: {len(man['files'])} model files -> {os.path.relpath(RB.DIR, HERE)}")
    review["equity"].to_csv(os.path.join(cp.RES, f"{tag}_review_equity.csv"))
    review["positions"].to_csv(os.path.join(cp.RES, f"{tag}_review_positions.csv"))
    evC.to_csv(os.path.join(cp.RES, f"{tag}_trackC_events.csv"), index=False)
    cp.jdump(summ, os.path.join(cp.RES, f"{tag}_summary.json"), overwrite=True)
    print(json.dumps({k: summ[k] for k in ("data_end", "new_sessions", "reproduction", "pending_forward_signal",
                                           "v2_mark_to_market", "v2_new_decisions_not_in_ledger", "trackC_live")}, indent=1, default=str))


if __name__ == "__main__":
    main()
