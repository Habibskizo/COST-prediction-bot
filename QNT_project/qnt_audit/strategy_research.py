"""Pre-registered strategy research (AUDIT_NOTES 4f). Uses ONLY decisions/outcomes before 2026-09-30."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_1samp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qnt_core as q  # noqa: E402

B = pd.Timestamp("2026-09-30")
COST = 0.0015  # fee 0.10% + slippage 0.05% per side
PERIODS = {"2018-09..2021": ("2018-01-01", "2021-12-31"), "2022-2023": ("2022-01-01", "2023-12-31"),
           "2024..2026-09": ("2024-01-01", "2026-09-29")}
OUT = os.path.join(ROOT, "audit_results")

df = q.load_qnt_csv(os.path.join(ROOT, "QNT_USD_1D_clean_New.csv"))
d = q.build_features(df)
# open(t+1) -> open(t+2): return earned by a position decided at the close of t
d["r_oo"] = d.Open.shift(-2) / d.Open.shift(-1) - 1
d["r_oo_date"] = pd.Series(d.index, index=d.index).shift(-2)
d = d[(d.index < B) & (d.r_oo_date < B)]          # every outcome strictly before the boundary


def bh_q(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    qv = np.empty(n); qv[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(qv, 1)

# ------------------------------------------------------------------ A. ICT / AMD flags
SETUPS = {"amd_bull": 1, "dist_up": 1, "amd_bear": -1, "dist_down": -1, "sweep_down": 1, "sweep_up": -1,
          "bos_up": 1, "bos_down": -1, "mss_up": 1, "mss_down": -1, "liq_wk_low": 1, "liq_wk_high": -1,
          "liq_prev_low": 1, "liq_prev_high": -1, "fvg_bull": 1, "fvg_bear": -1, "ob_bull": 1, "ob_bear": -1,
          "pd_discount(<0.25)": 1, "pd_premium(>0.75)": -1}
d["pd_discount(<0.25)"] = (d.pd_pos < 0.25).astype(int); d["pd_premium(>0.75)"] = (d.pd_pos > 0.75).astype(int)
rows = []
for h in (1, 3, 5):
    fwd = d.Open.shift(-(h + 1)) / d.Open.shift(-1) - 1     # enter next open, exit h sessions later at open
    ok = (pd.Series(d.index, index=d.index).shift(-(h + 1)) < B) & fwd.notna()
    for k, sg in SETUPS.items():
        m = (d[k] == 1) & ok
        s = sg * fwd[m]; base = sg * fwd[ok]
        if m.sum() < 10:
            continue
        hits = int((s > 0).sum()); p0 = float((base > 0).mean())
        per = {}
        for pn, (a, b) in PERIODS.items():
            sp = s.loc[a:b]
            per[pn] = 100 * (sp.mean() - base.loc[a:b].mean()) if len(sp) >= 5 else np.nan
        rows.append({"setup": k, "dir": "long" if sg > 0 else "short", "h": h, "n": int(m.sum()),
                     "hit_rate": hits / m.sum(), "base_hit": p0,
                     "edge_vs_base_%": 100 * (s.mean() - base.mean()),
                     "p_binom": binomtest(hits, int(m.sum()), p0, alternative="greater").pvalue,
                     "p_t(edge>0)": ttest_1samp(s - base.mean(), 0, alternative="greater").pvalue,
                     "long_net_%/trade": 100 * (fwd[m].mean() - 2 * COST) if sg > 0 else np.nan,
                     **{f"edge_{pn}": v for pn, v in per.items()}})
A = pd.DataFrame(rows)
A["q_BH"] = bh_q(A["p_t(edge>0)"].values)
A["stable_sign_3_periods"] = (A[[f"edge_{p}" for p in PERIODS]] > 0).all(axis=1)
A.to_csv(os.path.join(OUT, "ict_amd_setup_diagnostics.csv"), index=False)

# ------------------------------------------------------------ B. alternative strategies
c = d.Close
sma = {n: c.rolling(n).mean() for n in (5, 20, 50, 100, 200)}
rsi2 = 100 - 100 / (1 + c.diff().clip(lower=0).rolling(2).mean() / (-c.diff().clip(upper=0)).rolling(2).mean())
rv20 = np.log(c).diff().rolling(20).std() * np.sqrt(365)


def stateful(entry, exit_):
    pos, out = 0.0, []
    for e, x in zip(entry.values, exit_.values):
        pos = 1.0 if e else (0.0 if x else pos); out.append(pos)
    return pd.Series(out, index=entry.index)


def hold_n(sig, n):
    return sig.astype(float).rolling(n, min_periods=1).max()


hi20, lo10 = d.High.rolling(20).max().shift(1), d.Low.rolling(10).min().shift(1)
STRATS = {
    "Buy&Hold": pd.Series(1.0, index=d.index),
    "SMA50 trend": (c > sma[50]).astype(float),
    "SMA100 trend": (c > sma[100]).astype(float),
    "SMA200 trend": (c > sma[200]).astype(float),
    "SMA20/50 cross": (sma[20] > sma[50]).astype(float),
    "Donchian 20/10": stateful(c > hi20, c < lo10),
    "TSMOM 30d": (c / c.shift(30) > 1).astype(float),
    "TSMOM 90d": (c / c.shift(90) > 1).astype(float),
    "RSI2<10 & >SMA200": stateful((rsi2 < 10) & (c > sma[200]), c > sma[5]),
    "VolTarget SMA50 (40%)": (c > sma[50]).astype(float) * (0.40 / rv20).clip(upper=1.0),
    "ICT/AMD bull composite h3": hold_n((d.mss_up == 1) | (d.liq_wk_low == 1) | (d.amd_bull == 1) | (d.dist_up == 1), 3),
}


def perf(pos, r):
    pos = pos.fillna(0); net = pos * r - COST * pos.diff().abs().fillna(pos.iloc[0])
    eq = (1 + net).cumprod()
    yrs = len(net) / 365
    sh = net.mean() / net.std() * np.sqrt(365) if net.std() > 0 else np.nan
    return {"total_%": 100 * (eq.iloc[-1] - 1), "CAGR_%": 100 * (eq.iloc[-1] ** (1 / yrs) - 1),
            "sharpe": sh, "max_dd_%": 100 * (eq / eq.cummax() - 1).min(), "exposure_%": 100 * pos.mean(),
            "round_trips": float((pos.diff() > 0).sum())}


start = d.index[200]   # all indicators warm
res = []
for name, pos in STRATS.items():
    r = {"strategy": name, **{f"full_{k}": v for k, v in perf(pos.loc[start:], d.r_oo.loc[start:]).items()}}
    for pn, (a, b) in PERIODS.items():
        a = max(pd.Timestamp(a), start)
        pp = perf(pos.loc[a:b], d.r_oo.loc[a:b])
        r[f"sharpe_{pn}"], r[f"ret%_{pn}"] = pp["sharpe"], pp["total_%"]
    res.append(r)
R = pd.DataFrame(res).set_index("strategy")
bh = R.loc["Buy&Hold"]
sp_cols = [f"sharpe_{p}" for p in PERIODS]
R["min_period_sharpe"] = R[sp_cols].min(axis=1)
R["qualifies"] = ((R[sp_cols] > 0).all(axis=1) & (R.full_sharpe >= bh.full_sharpe)
                  & (R["full_max_dd_%"] > bh["full_max_dd_%"]) & (R.index != "Buy&Hold"))
R.to_csv(os.path.join(OUT, "strategy_research_pre_test.csv"))
sel = R[R.qualifies].sort_values("min_period_sharpe", ascending=False)
SELECTED = sel.index[0] if len(sel) else None

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"Data used: {start.date()} .. {d.index[-1].date()} (outcomes < {B.date()}); cost {COST:.2%}/side\n")
print("A. ICT/AMD flags (edge = signed return minus unconditional, % per signal)")
show = A.sort_values("p_t(edge>0)")[["setup", "dir", "h", "n", "hit_rate", "base_hit", "edge_vs_base_%", "p_t(edge>0)", "q_BH",
                                      "stable_sign_3_periods", "long_net_%/trade"]]
print(show.head(15).round(4).to_string(index=False))
print(f"\n{len(A)} tests | q_BH<0.10: {(A.q_BH < 0.10).sum()} | stable sign all 3 periods: {A.stable_sign_3_periods.sum()}"
      f" | of those also p<0.05: {(A.stable_sign_3_periods & (A['p_t(edge>0)'] < 0.05)).sum()}")
print("\nB. Strategies (pre-test only)")
print(R[["full_total_%", "full_CAGR_%", "full_sharpe", "full_max_dd_%", "full_exposure_%", "full_round_trips"] + sp_cols
        + ["qualifies"]].round(2).to_string())
print("\nSELECTED (pre-registered rule):", SELECTED)
with open(os.path.join(OUT, "strategy_selected.txt"), "w") as f:
    f.write(f"{SELECTED}\nselected {pd.Timestamp.utcnow().isoformat()} using data < {B.date()} only\n")
