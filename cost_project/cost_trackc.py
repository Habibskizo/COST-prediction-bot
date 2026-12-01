"""Track C - recurrent deep-learning return forecaster (GRU / LSTM) with four explicit agents.

Added on 2026-11-24 to follow the course methodology (LSTM or GRU forecasting a return at a defined horizon,
MAE/RMSE, four agents: forecast / strategy / risk / execution). See AUDIT_NOTES.md §6r.

    python cost_trackc.py search    validation 2012-2015 only -> frozen/config_C.json (refuses to run twice)
    python cost_trackc.py test      writes frozen/TRACKC_LOCK.json first (refuses to run twice), then
                                    confirmation 2016-2020, final test 2021-2026 and review window Oct-Nov 2026

HONEST STATUS. Track C was designed AFTER the final test of Tracks A/B/v2 had been opened (2026-11-21) and after the
review-window results had been seen. Its settings are chosen on the 2012-2015 validation years only and frozen before
any test row is scored, and nothing is changed after the test - but it is NOT a blind pre-registration like v2.
The headline of the project stays the pre-registered v2 selection (Buy & Hold). Track C is reported beside it.

Design (all fixed here, before any test result):
  * Target: next-session open-to-open return  r[t] = Open[t+2] / Open[t+1] - 1  (decision at the close of t, fill at
    the open of t+1, i.e. exactly the return the position earns). Outcome date = session t+2 -> used for purging.
  * Inputs: the 19 Track-B features + log returns over 1, 5, 10 days (22 features), sequences of `lookback` sessions.
    RobustScaler on training rows only; target standardised with the training mean/std only.
  * Network: Input -> GRU|LSTM(units) -> Dropout(0.2) -> Dense(16, relu) -> Dense(1), Adam 1e-3, MSE loss,
    batch 128, <= 60 epochs, early stopping (patience 8) on a purged chronological inner 85/15 split.
  * Ensemble of seeds; forecast = mean, uncertainty = std across seeds and the share of seeds that agree on the sign.
  * Search (validation 2012-2015, model trained on outcomes < 2012-01-01, 3 seeds): cell {GRU, LSTM} x units {16, 32}
    x lookback {20, 60}; criterion = lowest validation MSE. Then the strategy threshold tau in {0, 0.05%, 0.10%} is
    chosen on the same validation years (5 seeds) by net Sharpe of the full agent simulation; ties -> larger tau.
  * Agents (rules fixed here):
      1 Forecast agent : ensemble forecast mu, uncertainty sd, sign agreement.
      2 Strategy agent : LONG if mu > tau, EXIT if mu < -tau, otherwise keep the current state (hysteresis).
      3 Risk agent     : long-only, no leverage, size = min(1, 0.40 / rv20) (vol target, as Track B); a new entry is
                         blocked if fewer than 60% of the seeds agree that mu > 0; max-loss rule: if the portfolio is
                         20% below its running peak the position is closed and no entry is allowed for 20 sessions
                         (then the peak is reset); cash is checked at execution.
      4 Execution agent: fills at the next open with 0.05% slippage and 0.10% commission, rebalances only on an
                         in/out change or a weight change > 0.10 (same engine as Track B / v2), and writes an event
                         record (agent id, forecast, signal, action, quantity, value before/after) for every session.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cost_pipeline as cp  # noqa: E402

q = cp.q
FEATS_C = cp.FEATS_B + ["log_ret1", "log_ret5", "log_ret10"]
CFG_PATH = os.path.join(cp.FROZEN, "config_C.json")
LOCK = os.path.join(cp.FROZEN, "TRACKC_LOCK.json")
GRID = list(itertools.product(["GRU", "LSTM"], [16, 32], [20, 60]))
TAUS = [0.0, 0.0005, 0.0010]
DD_LIMIT, COOLDOWN, AGREE_MIN = 0.20, 20, 0.60
REVIEW_B, REVIEW_E = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-12-01")
R = lambda name: os.path.join(cp.RES, f"C_{name}")


# ------------------------------------------------------------------------------ data / windows
def sequences(d, lb):
    """X[i] = the lb sessions ending at decision date idx[i]; target = next open-to-open return; outcome date."""
    fwd, _, out = cp.target_B(d, 1)
    V = d[FEATS_C].values.astype("float32")
    X = np.stack([V[i - lb + 1:i + 1] for i in range(lb - 1, len(V))])
    idx = d.index[lb - 1:]
    return X, idx, fwd.values[lb - 1:], pd.DatetimeIndex(out.values[lb - 1:])


def build(cell, units, lb, nf):
    from tensorflow import keras
    from tensorflow.keras import layers
    m = keras.Sequential([layers.Input((lb, nf)), getattr(layers, cell)(units), layers.Dropout(0.2),
                          layers.Dense(16, activation="relu"), layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def fit_predict(X, idx, fwd, out, boundary, te, cfg, seeds):
    """Train on rows whose outcome is < boundary (purged), predict rows `te`. Returns (pred matrix seeds x n, info)."""
    from sklearn.preprocessing import RobustScaler
    from tensorflow import keras
    from tensorflow.keras import callbacks
    tr = q.eligible_before(idx, fwd, out, boundary)
    assert (out[tr] < boundary).all(), "purging violated"
    fit, iva = q.purged_inner_split(tr, idx, out)
    nf = X.shape[2]
    sc = RobustScaler().fit(X[fit][:, -1, :])                 # each training session once (its last-row values)
    S = lambda A: sc.transform(A.reshape(-1, nf)).reshape(A.shape).astype("float32")
    mu, sd = float(np.mean(fwd[fit])), float(np.std(fwd[fit]))
    yz = ((fwd - mu) / sd).astype("float32")
    Xf, Xv, Xt = S(X[fit]), S(X[iva]), S(X[te])
    P, ep = [], []
    for s in seeds:
        keras.backend.clear_session(); keras.utils.set_random_seed(s)
        m = build(cfg["cell"], cfg["units"], cfg["lookback"], nf)
        h = m.fit(Xf, yz[fit], validation_data=(Xv, yz[iva]), epochs=60, batch_size=128, verbose=0,
                  callbacks=[callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
        P.append(m.predict(Xt, verbose=0).ravel() * sd + mu); ep.append(len(h.history["loss"]))
    info = {"boundary": str(pd.Timestamp(boundary).date()), "train_rows": len(tr), "fit_rows": len(fit),
            "inner_val_rows": len(iva), "last_train_outcome": str(out[tr].max().date()), "train_mean": mu,
            "train_std": sd, "epochs": ep}
    return np.array(P), info


def pred_frame(P, idx, fwd, te, info):
    return pd.DataFrame({"mu": P.mean(0), "sd": P.std(0), "agree_up": (P > 0).mean(0), "fwd": fwd[te],
                         "train_mean": info["train_mean"]}, index=idx[te])


# ------------------------------------------------------------------------------ metrics
def forecast_metrics(p):
    from scipy.stats import spearmanr
    p = p[p.fwd.notna()]
    e = p.fwd - p.mu
    rmse = lambda x: float(np.sqrt(np.mean(np.square(x))))
    return {"n": int(len(p)),
            "MAE_%": float(100 * e.abs().mean()), "RMSE_%": float(100 * rmse(e)),
            "MAE_zero_%": float(100 * p.fwd.abs().mean()), "RMSE_zero_%": float(100 * rmse(p.fwd)),
            "MAE_trainmean_%": float(100 * (p.fwd - p.train_mean).abs().mean()),
            "RMSE_trainmean_%": float(100 * rmse(p.fwd - p.train_mean)),
            "directional_acc_%": float(100 * ((p.mu > 0) == (p.fwd > 0)).mean()),
            "always_up_acc_%": float(100 * (p.fwd > 0).mean()),
            "IC_spearman": float(spearmanr(p.mu, p.fwd).statistic),
            "share_mu_positive_%": float(100 * (p.mu > 0).mean()),
            "mean_seed_sd_%": float(100 * p.sd.mean())}


# ------------------------------------------------------------------------------ the four agents
def forecast_agent(row):
    return {"mu": float(row.mu), "sd": float(row.sd), "agree_up": float(row.agree_up)}


def strategy_agent(f, state, tau):
    if f["mu"] > tau: return "LONG"
    if f["mu"] < -tau: return "EXIT"
    return "LONG" if state else "EXIT"                         # hysteresis: keep the current state


def risk_agent(signal, f, rv20, in_pos, dd, cooldown):
    if cooldown > 0: return 0.0, f"max-loss cooldown ({cooldown} sessions left)"
    if dd <= -DD_LIMIT: return 0.0, f"max-loss rule: portfolio {100 * dd:.1f}% below peak -> close and pause"
    if signal != "LONG": return 0.0, "strategy says EXIT"
    if not in_pos and f["agree_up"] < AGREE_MIN: return 0.0, "entry blocked: seeds disagree on the sign"
    return float(min(1.0, cp.VOL_TARGET / rv20)), "approved, vol-targeted size"


def run_agents(pred, d, tau, initial=cp.INITIAL, fee=cp.FEE, slip=cp.SLIP, band=cp.BAND, agent_id="COST-C-RNN"):
    """Agents decide at each close; the execution agent fills at the next open (same engine as cp.simulate_w)."""
    cash, units = initial, 0.0
    eq = {pred.index[0]: initial}; peak, cool = initial, 0
    fees = slipc = 0.0; n_tr = 0; ev, w = [], {}
    for t in pred.index:
        pos = d.index.get_loc(t)
        if pos + 1 >= len(d): break
        v_close = cash + units * float(d.Close.iloc[pos]); peak = max(peak, v_close); dd = v_close / peak - 1
        f = forecast_agent(pred.loc[t]); sig = strategy_agent(f, units > 0, tau)
        tgt, why = risk_agent(sig, f, float(d.rv20.iloc[pos]), units > 0, dd, cool)
        if cool > 0: cool -= 1
        elif dd <= -DD_LIMIT: cool, peak = COOLDOWN, v_close    # pause, then restart the drawdown count
        w[t] = tgt
        o, cl, nxt = float(d.Open.iloc[pos + 1]), float(d.Close.iloc[pos + 1]), d.index[pos + 1]
        E = cash + units * o; cur = units * o / E if E > 0 else 0.0; action, qty = "HOLD", 0.0
        if ((tgt > 0) != (units > 0)) or abs(tgt - cur) > band:
            du = (tgt * E / o if tgt > 0 else 0.0) - units
            if du > 0:
                price = o * (1 + slip); du = min(du, cash / (price * (1 + fee)))
                cash -= du * price * (1 + fee); units += du; action = "BUY"
            else:
                price = o * (1 - slip); cash += -du * price * (1 - fee); units -= -du; action = "SELL"
                if tgt == 0: units = 0.0
            fees += abs(du) * price * fee; slipc += abs(du) * o * slip; n_tr += 1; qty = abs(du)
        eq[nxt] = cash + units * cl
        ev.append({"decision_date": t, "fill_date": nxt, "agent_id": agent_id, "forecast_mu_%": 100 * f["mu"],
                   "forecast_sd_%": 100 * f["sd"], "seed_agree_up": f["agree_up"], "strategy_signal": sig,
                   "risk_target_weight": tgt, "risk_reason": why, "action": action, "quantity": qty,
                   "fill_price": o if action != "HOLD" else np.nan, "units_after": units, "cash_after": cash,
                   "portfolio_before": v_close, "portfolio_after": eq[nxt]})
    # end state after the last filled decision (used to form the pending decision at the newest close)
    return pd.Series(eq), pd.Series(w), pd.DataFrame(ev), {"trades": n_tr, "fees_usd": fees, "slippage_usd": slipc,
                                                           "end_state": {"cash": cash, "units": units, "peak": peak, "cool": cool}}


def round_trips(units, px_open, eq_index, d, fee=cp.FEE, slip=cp.SLIP):
    """Entry->exit cycles from a daily units path; an open trade at the end is valued at the last close."""
    trips, cur, cost = [], None, 0.0
    u = units.reindex(eq_index).ffill().fillna(0.0)
    prev = 0.0
    for t, x in u.items():
        if x > 0 and prev == 0: cur = {"entry": t, "val_in": 0.0, "val_out": 0.0}
        if cur is not None:
            o = float(d.Open.loc[t])
            if x > prev: cur["val_in"] += (x - prev) * o * (1 + slip) * (1 + fee)
            elif x < prev: cur["val_out"] += (prev - x) * o * (1 - slip) * (1 - fee)
        if x == 0 and prev > 0 and cur is not None:
            trips.append({**cur, "exit": t, "pnl": cur["val_out"] - cur["val_in"], "open": False}); cur = None
        prev = x
    if cur is not None:
        trips.append({**cur, "exit": u.index[-1], "pnl": cur["val_out"] + prev * float(d.Close.loc[u.index[-1]]) - cur["val_in"],
                      "open": True})
    return pd.DataFrame(trips)


# ------------------------------------------------------------------------------ stages
def stage_search():
    if os.path.exists(CFG_PATH):
        raise SystemExit("frozen/config_C.json exists; Track C selection already done - refusing to redo")
    df, d, rep = cp.load()
    rows, keep = [], {}
    for i, (cell, units, lb) in enumerate(GRID, 1):
        t0 = time.time(); cfg = {"cell": cell, "units": units, "lookback": lb}
        X, idx, fwd, out = sequences(d, lb)
        va = np.where((idx >= cp.VAL_START) & np.isfinite(fwd) & (out < cp.VAL_END_EXCL))[0]
        P, info = fit_predict(X, idx, fwd, out, cp.VAL_START, va, cfg, [cp.SEED + s for s in range(3)])
        m = forecast_metrics(pred_frame(P, idx, fwd, va, info))
        rows.append({**cfg, "val_MSE_x1e4": float(np.mean((fwd[va] - P.mean(0)) ** 2) * 1e4), **m, "epochs": info["epochs"]})
        print(f"C trial {i}/{len(GRID)} {cfg} RMSE {m['RMSE_%']:.4f}% (zero {m['RMSE_zero_%']:.4f}%) "
              f"dir {m['directional_acc_%']:.1f}% ({time.time() - t0:.0f}s)", flush=True)
    s = pd.DataFrame(rows).sort_values("val_MSE_x1e4", kind="stable")
    s.to_csv(R("validation_search.csv"), index=False)
    b = s.iloc[0]; cfg = {"cell": b.cell, "units": int(b.units), "lookback": int(b.lookback)}
    # strategy threshold, same validation years, the selected network with the evaluation ensemble (5 seeds)
    X, idx, fwd, out = sequences(d, cfg["lookback"])
    va = np.where((idx >= cp.VAL_START) & (idx < cp.VAL_END_EXCL))[0]
    P, info = fit_predict(X, idx, fwd, out, cp.VAL_START, va, cfg, [cp.SEED + s for s in range(5)])
    pv = pred_frame(P, idx, fwd, va, info); pv.to_csv(R("validation_predictions.csv"))
    tr = []
    for tau in TAUS:
        eq, _, _, s_ = run_agents(pv, d, tau)
        tr.append({"tau": tau, **cp.perf(eq), **s_})
    tdf = pd.DataFrame(tr); tdf.to_csv(R("validation_tau.csv"), index=False)
    best = tdf.sort_values(["sharpe_ann252", "tau"], ascending=[False, False], kind="stable").iloc[0]
    cfg.update(tau=float(best.tau), val_MSE_x1e4=float(b.val_MSE_x1e4), val_RMSE_pct=float(b["RMSE_%"]),
               val_RMSE_zero_pct=float(b["RMSE_zero_%"]), val_directional_acc_pct=float(b["directional_acc_%"]),
               val_tau_sharpe=float(best.sharpe_ann252), features=FEATS_C, seeds_eval=5,
               selection=f"{len(GRID)}-config grid cell x units x lookback, lowest validation MSE 2012-2015 (3 seeds); "
                         f"tau from {TAUS} by validation net Sharpe (5 seeds), ties -> larger tau",
               disclosure="designed after the A/B/v2 final test had been opened; settings from validation only",
               env=cp.env(), data_sha=rep["COST"]["sha256"], frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    cp.jdump(cfg, CFG_PATH)
    print("FROZEN C:", json.dumps(cfg, default=str), flush=True)


def walk_forward(d, cfg, years, tag):
    X, idx, fwd, out = sequences(d, cfg["lookback"])
    ps, refits = [], []
    for Y in years:
        B, E = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        te = np.where((idx >= B) & (idx < E))[0]
        if len(te) == 0: continue
        P, info = fit_predict(X, idx, fwd, out, B, te, cfg, [cp.SEED + s for s in range(cfg["seeds_eval"])])
        ps.append(pred_frame(P, idx, fwd, te, info)); refits.append({"year": Y, **info})
        print(f"C {tag} {Y}: train {info['train_rows']}, test {len(te)}, epochs {info['epochs']}", flush=True)
    return pd.concat(ps), refits


def review_window(d, cfg, end=None):
    """Predictions for decisions REVIEW_B <= t < end (default REVIEW_E). The model is the single refit at REVIEW_B,
    so a later `end` only adds rows to predict (used by the forward Track C live paper ledger); nothing is refit."""
    X, idx, fwd, out = sequences(d, cfg["lookback"])
    te = np.where((idx >= REVIEW_B) & (idx < (REVIEW_E if end is None else pd.Timestamp(end))))[0]
    P, info = fit_predict(X, idx, fwd, out, REVIEW_B, te, cfg, [cp.SEED + s for s in range(cfg["seeds_eval"])])
    return pred_frame(P, idx, fwd, te, info), info


def evaluate(p, d, cfg, tag):
    eq, w, ev, s = run_agents(p, d, cfg["tau"])
    eq2, s2 = cp.simulate_w(w, d)                              # same weights through the official engine
    assert np.allclose(eq.values, eq2.reindex(eq.index).values, rtol=0, atol=1e-6), "engine mismatch"
    trips = round_trips(ev.set_index("fill_date").units_after, d.Open, eq.index, d)
    bh = cp.simulate_w(pd.Series(1.0, index=p.index), d)[0]
    ev.to_csv(R(f"{tag}_events.csv"), index=False); p.to_csv(R(f"{tag}_predictions.csv"))
    pd.DataFrame({"Track C": eq, "Buy&Hold": bh}).to_csv(R(f"{tag}_equity.csv"))
    return {"forecast": forecast_metrics(p), "portfolio": {**cp.perf(eq), **s, "exposure_%": float(100 * (w > 0).mean()),
            "round_trips": int(len(trips)), "win_rate_%": float(100 * (trips.pnl > 0).mean()) if len(trips) else np.nan,
            "max_loss_rule_triggers": int(ev.risk_reason.str.startswith("max-loss rule").sum())},
            "buy_hold": cp.perf(bh)}


def stage_test():
    if not os.path.exists(CFG_PATH): raise SystemExit("run `search` first")
    if os.path.exists(LOCK): raise SystemExit("frozen/TRACKC_LOCK.json exists - Track C test already run; refusing")
    cfg = json.load(open(CFG_PATH)); df, d, rep = cp.load()
    cp.jdump({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "config_C": {k: cfg[k] for k in ("cell", "units", "lookback", "tau")},
              "data_sha": rep["COST"]["sha256"], "data_end": str(d.index.max().date()),
              "windows": {"confirm": "2016-2020", "final_test": "2021-2026", "review": "2026-10-01..2026-11-30"}}, LOCK)
    summ = {"config": cfg}
    for tag, years in (("confirm", cp.CONF_YEARS), ("holdout", range(cp.HOLD_FIRST, d.index.max().year + 1))):
        p, ref = walk_forward(d, cfg, years, tag)
        summ[tag] = {**evaluate(p, d, cfg, tag), "refits": ref}
        print(tag, json.dumps({k: summ[tag][k] for k in ("forecast", "portfolio")}, default=str), flush=True)
    p, ref = review_window(d, cfg)
    summ["octnov"] = {**evaluate(p, d, cfg, "octnov"), "refits": [ref]}
    print("octnov", json.dumps({k: summ["octnov"][k] for k in ("forecast", "portfolio")}, default=str), flush=True)
    summ["env"] = cp.env()
    cp.jdump(summ, R("summary.json"))


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st == "search": stage_search()
    elif st == "test": stage_test()
    else: raise SystemExit(__doc__)
