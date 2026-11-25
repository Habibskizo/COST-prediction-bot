"""Rule-based technical strategies from Strategies.jpeg (17 types), applied to COST under the project's protocol.

    python cost_rules.py select    parameters per strategy chosen on 2000-2015 only; qualification judged on 2016-2020;
                                   writes frozen/config_rules.json (refuses to run twice)
    python cost_rules.py test      writes frozen/RULES_LOCK.json first (refuses twice), then the final test
                                   2021-01-04 -> data end and the review window Oct-Nov 2026, for EVERY strategy

Added 2026-11-24 at the user's request (AUDIT_NOTES §6r). The picture's numbers come from another study on other tickers
(TSLA, HYG, XLB, ...) and say nothing about COST. Here:
  * long-only (no shorting, no leverage), signal at the close of t, fill at the next open, 0.10% commission + 0.05% slippage,
    USD 1M cash at the start of every window - the same engine as Track B / v2 (cost_pipeline.simulate_w);
  * every indicator uses data up to the close of t only (checked by a truncation test);
  * parameters: a small, standard grid per strategy; the choice = highest net Sharpe on 2000-01-01 .. 2015-12-31;
  * QUALIFICATION (fixed before the test): on 2016-2020 the strategy must have net profit > 0, Sharpe >= buy & hold and
    a shallower maximum drawdown than buy & hold (the v2 rule). Only qualified strategies may be considered for adoption;
  * the final test is reported for ALL strategies, so that nothing is cherry-picked. A strategy that is profitable only on
    the test is NOT adopted (that would be selection on the holdout).
Disclosure: designed after the A/B/v2 final test had been opened; settings use pre-2016 data only.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cost_pipeline as cp  # noqa: E402

CFG_PATH = os.path.join(cp.FROZEN, "config_rules.json")
LOCK = os.path.join(cp.FROZEN, "RULES_LOCK.json")
WIN = {"selection": ("2000-01-01", "2015-12-31"), "confirm": ("2016-01-01", "2020-12-31"),
       "holdout": ("2021-01-01", "2026-12-31"), "octnov": ("2026-10-01", "2026-11-30")}
R = lambda name: os.path.join(cp.RES, f"rules_{name}")


# ------------------------------------------------------------------------------ indicators (causal)
def sma(x, n): return x.rolling(n).mean()
def ema(x, n): return x.ewm(span=n, adjust=False).mean()
def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))
def atr(df, n):
    pc = df.Close.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()
def bbands(c, n, k):
    m, s = sma(c, n), c.rolling(n).std(ddof=0); return m - k * s, m, m + k * s


def state(enter, exit_):
    """Long/flat state machine: 1 after an entry signal, 0 after an exit signal, otherwise unchanged."""
    out, pos = np.zeros(len(enter)), 0.0
    en, ex = enter.fillna(False).values, exit_.fillna(False).values
    for i in range(len(en)):
        if pos == 0 and en[i]: pos = 1.0
        elif pos == 1 and ex[i]: pos = 0.0
        out[i] = pos
    return pd.Series(out, index=enter.index)


def hold_n(enter, n):
    """Enter on the signal, exit after n sessions."""
    out, left = np.zeros(len(enter)), 0
    for i, e in enumerate(enter.fillna(False).values):
        if left == 0 and e: left = n
        out[i] = 1.0 if left > 0 else 0.0
        left = max(0, left - 1)
    return pd.Series(out, index=enter.index)


def linreg_slope(y, n):
    t = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    sy, st, sty, stt = y.rolling(n).sum(), t.rolling(n).sum(), (t * y).rolling(n).sum(), (t * t).rolling(n).sum()
    return (n * sty - st * sy) / (n * stt - st ** 2)


# ------------------------------------------------------------------------------ the 17 strategies
def sig(name, df, p):
    c, h, l, v = df.Close, df.High, df.Low, df.Volume
    if name == "rsi_threshold":
        r = rsi(c, 14); return state(r < p["lo"], r > p["hi"])
    if name == "rsi_mean_reversion":
        r = rsi(c, p["n"]); return state((r < p["lo"]) & (c > sma(c, 200)), c > sma(c, 5))
    if name == "bb_reversion":
        lo, m, _ = bbands(c, p["n"], p["k"]); return state(c < lo, c > m)
    if name == "percent_b_reversion":
        lo, m, up = bbands(c, 20, 2.0); pb = (c - lo) / (up - lo); return state(pb < p["lo"], pb > p["hi"])
    if name == "keltner_mean_reversion":
        e, a = ema(c, 20), atr(df, 20); return state(c < e - p["m"] * a, c > e)
    if name == "bb_rsi_combo":
        lo, m, _ = bbands(c, 20, p["k"]); return state((c < lo) & (rsi(c, 14) < p["lo"]), c > m)
    if name == "linear_regression_slope":
        s = linreg_slope(np.log(c), p["n"]); return (s > 0).astype(float)
    if name == "atr_breakout":
        m, a = sma(c, 20), atr(df, 20); return state(c > m + p["m"] * a, c < m)
    if name == "price_sma_crossover":
        return (c > sma(c, p["n"])).astype(float)
    if name == "vwma_crossover":
        vw = lambda n: (c * v).rolling(n).sum() / v.rolling(n).sum(); return (vw(p["f"]) > vw(p["s"])).astype(float)
    if name == "bb_bandwidth":
        lo, m, up = bbands(c, 20, 2.0); bw = (up - lo) / m
        squeeze = bw.shift(1) < bw.shift(1).rolling(120).quantile(p["q"])
        return state(squeeze & (c > up), c < m)
    if name == "pivot_bounce":
        P = ((h + l + c) / 3).shift(1); S1 = 2 * P - h.shift(1); return hold_n((l <= S1) & (c > S1), p["hold"])
    if name == "volume_trend_combo":
        m = sma(c, p["n"]); return state((c > m) & (v > p["m"] * sma(v, 20)), c < m)
    if name == "ema_crossover":
        return (ema(c, p["f"]) > ema(c, p["s"])).astype(float)
    if name == "macd_zero_cross":
        macd = ema(c, p["f"]) - ema(c, p["s"]); return (macd - ema(macd, 9) > 0).astype(float) * (macd > 0)
    if name == "ichimoku_cloud":
        a, b, z = p["t"], p["k"], p["b"]
        ten, kij = (h.rolling(a).max() + l.rolling(a).min()) / 2, (h.rolling(b).max() + l.rolling(b).min()) / 2
        spA = ((ten + kij) / 2).shift(b); spB = ((h.rolling(z).max() + l.rolling(z).min()) / 2).shift(b)
        top, bot = np.maximum(spA, spB), np.minimum(spA, spB)
        return state((c > top) & (ten > kij), c < bot)
    if name == "cci_strategy":
        tp = (h + l + c) / 3; m = sma(tp, 20); md = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        cci = (tp - m) / (0.015 * md); return state(cci < -p["k"], cci > 0)
    raise KeyError(name)


G = {"rsi_threshold": [{"lo": lo, "hi": hi} for lo in (25, 30, 35) for hi in (50, 60, 70)],
     "rsi_mean_reversion": [{"n": n, "lo": lo} for n in (2, 3) for lo in (5, 10, 15)],
     "bb_reversion": [{"n": n, "k": k} for n in (10, 20) for k in (1.5, 2.0, 2.5)],
     "percent_b_reversion": [{"lo": lo, "hi": hi} for lo in (0.0, 0.1, 0.2) for hi in (0.8, 1.0)],
     "keltner_mean_reversion": [{"m": m} for m in (1.0, 1.5, 2.0, 2.5)],
     "bb_rsi_combo": [{"k": k, "lo": lo} for k in (1.5, 2.0) for lo in (30, 40, 50)],
     "linear_regression_slope": [{"n": n} for n in (20, 50, 100, 200)],
     "atr_breakout": [{"m": m} for m in (0.5, 1.0, 1.5)],
     "price_sma_crossover": [{"n": n} for n in (20, 50, 100, 200)],
     "vwma_crossover": [{"f": f, "s": s} for f, s in ((10, 30), (20, 50), (50, 200))],
     "bb_bandwidth": [{"q": q} for q in (0.2, 0.3, 0.5)],
     "pivot_bounce": [{"hold": n} for n in (1, 3, 5, 10)],
     "volume_trend_combo": [{"n": n, "m": m} for n in (20, 50) for m in (1.0, 1.5)],
     "ema_crossover": [{"f": f, "s": s} for f, s in ((12, 26), (20, 50), (50, 200))],
     "macd_zero_cross": [{"f": f, "s": s} for f, s in ((12, 26), (8, 21), (19, 39))],
     "ichimoku_cloud": [{"t": t, "k": k, "b": b} for t, k, b in ((9, 26, 52), (7, 22, 44), (20, 60, 120))],
     "cci_strategy": [{"k": k} for k in (100, 150, 200)]}


def run(df, w_full, window):
    a, b = WIN[window]; idx = df.index[(df.index >= a) & (df.index <= b)]
    eq, s = cp.simulate_w(w_full.reindex(idx).fillna(0.0), df)
    return eq, s


def bh(df, window):
    a, b = WIN[window]; idx = df.index[(df.index >= a) & (df.index <= b)]
    return cp.simulate_w(pd.Series(1.0, index=idx), df)


def row(eq, s):
    return {**cp.perf(eq), "net_profit_usd": float(eq.iloc[-1] - eq.iloc[0]), "costs_usd": s["fees_usd"] + s["slippage_usd"],
            "trades": s["trades"], "exposure_%": s["exposure_%"]}


def causality_check(df, name, p):
    full = sig(name, df, p); cut = df.index[len(df) // 2]
    part = sig(name, df.loc[:cut], p)
    return bool(np.allclose(full.loc[:cut].values, part.values, equal_nan=True))


def stage_select():
    if os.path.exists(CFG_PATH): raise SystemExit("frozen/config_rules.json exists - selection already done; refusing")
    df, d, rep = cp.load()
    bh_sel, bh_conf = row(*bh(df, "selection")), row(*bh(df, "confirm"))
    grid_rows, cfg = [], {}
    for name, grid in G.items():
        best = None
        for p in grid:
            r = row(*run(df, sig(name, df, p), "selection"))
            grid_rows.append({"strategy": name, "params": json.dumps(p), **r})
            if best is None or (np.nan_to_num(r["sharpe_ann252"], nan=-9) > np.nan_to_num(best[1]["sharpe_ann252"], nan=-9)): best = (p, r)
        p = best[0]; rc = row(*run(df, sig(name, df, p), "confirm"))
        qual = rc["net_profit_usd"] > 0 and rc["sharpe_ann252"] >= bh_conf["sharpe_ann252"] and rc["max_dd_%"] > bh_conf["max_dd_%"]
        cfg[name] = {"params": p, "selection": best[1], "confirm": rc, "qualified": bool(qual), "causal": causality_check(df, name, p)}
        print(f"{name:25s} {p}  sel Sharpe {best[1]['sharpe_ann252']:.2f}  conf ret {rc['return_%']:7.1f}% Sharpe {rc['sharpe_ann252']:.2f} "
              f"DD {rc['max_dd_%']:.1f}%  qualified={qual}  causal={cfg[name]['causal']}", flush=True)
    pd.DataFrame(grid_rows).to_csv(R("selection_grid.csv"), index=False)
    out = {"strategies": cfg, "buy_hold": {"selection": bh_sel, "confirm": bh_conf},
           "rule": "params: max net Sharpe 2000-2015; qualified: 2016-2020 net profit>0, Sharpe>=B&H, maxDD shallower than B&H",
           "data_sha": rep["COST"]["sha256"], "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "env": cp.env()}
    cp.jdump(out, CFG_PATH)
    print("B&H confirm", json.dumps(bh_conf), "\nqualified:", [k for k, v in cfg.items() if v["qualified"]], flush=True)


def stage_test():
    if not os.path.exists(CFG_PATH): raise SystemExit("run `select` first")
    if os.path.exists(LOCK): raise SystemExit("frozen/RULES_LOCK.json exists - rules test already run; refusing")
    cfg = json.load(open(CFG_PATH)); df, d, rep = cp.load()
    cp.jdump({"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "params": {k: v["params"] for k, v in cfg["strategies"].items()},
              "qualified": [k for k, v in cfg["strategies"].items() if v["qualified"]], "data_sha": rep["COST"]["sha256"]}, LOCK)
    res, eqs = {}, {}
    for window in ("holdout", "octnov"):
        e0, s0 = bh(df, window); res[(window, "Buy & Hold")] = row(e0, s0); eqs[(window, "Buy & Hold")] = e0
        for name, v in cfg["strategies"].items():
            e, s = run(df, sig(name, df, v["params"]), window)
            res[(window, name)] = {**row(e, s), "qualified": v["qualified"]}; eqs[(window, name)] = e
    T = pd.DataFrame(res).T; T.index.names = ["window", "strategy"]; T.to_csv(R("test_results.csv"))
    for window in ("holdout", "octnov"):
        pd.DataFrame({k[1]: v for k, v in eqs.items() if k[0] == window}).to_csv(R(f"{window}_equity.csv"))
    print(T[["return_%", "sharpe_ann252", "max_dd_%", "trades", "qualified"]].round(2).to_string(), flush=True)


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st == "select": stage_select()
    elif st == "test": stage_test()
    else: raise SystemExit(__doc__)
