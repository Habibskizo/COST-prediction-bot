"""Deterministic unit tests for qnt_core. Run: python qnt_audit/test_qnt_core.py"""
import copy
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qnt_core as q  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "QNT_USD_1D_clean_New.csv")
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

# ------------------------------------------------------------------ feature causality

def test_feature_causality():
    df = q.load_qnt_csv(CSV)
    full = q.build_features(df)
    rng = np.random.default_rng(0)
    cut_dates = list(full.index[rng.choice(np.arange(200, len(full) - 5), 25, replace=False)]) + [pd.Timestamp("2026-09-29")]
    worst = 0.0
    for t in cut_dates:
        part = q.build_features(df.loc[:t])
        a, b = full.loc[t, q.ALL_FEATURES].astype(float), part.loc[t, q.ALL_FEATURES].astype(float)
        diff = np.nanmax(np.abs(a.values - b.values) / (1 + np.abs(a.values)))
        worst = max(worst, diff)
    check("features at t identical when future rows are removed (26 dates, 47 features)", worst < 1e-9, f"max rel diff {worst:.2e}")


def test_pivot_not_early():
    # A single spike at bar 10 must not appear in last_sh before bar 10+K.
    n, K = 40, 3
    idx = pd.date_range("2020-01-01", periods=n)
    hi = np.full(n, 10.0); hi[10] = 20.0
    df = pd.DataFrame({"Open": 9.5, "High": hi, "Low": 9.0, "Close": 9.8, "Volume": 1.0}, index=idx)
    is_sh = df.High == df.High.rolling(2 * K + 1, center=True).max()
    last_sh = df.High.shift(K).where(is_sh.shift(K, fill_value=False)).ffill()
    first_seen = last_sh[last_sh == 20.0].index.min()
    check("ICT swing high first visible exactly K bars after the pivot", first_seen == idx[10 + K], str(first_seen.date()))

# ---------------------------------------------------------------- labels and purging

def _toy(n=20, h=1):
    idx = pd.date_range("2021-01-01", periods=n)
    d = pd.DataFrame({"Close": np.linspace(1, 2, n), "f": np.arange(n, dtype=float)}, index=idx)
    return q.add_labels(d, h)


def test_label_timing_and_purge():
    for h in (1, 3):
        d = _toy(h=h)
        check(f"h={h}: outcome_date is exactly h rows later", (d.outcome_date.iloc[0] - d.index[0]).days == h)
        Xw, idx, fwd, out = q.windowed(d, ["f"], 2)
        B = pd.Timestamp("2021-01-11")
        pos = q.eligible_before(idx, fwd, out, B)
        check(f"h={h}: every eligible training outcome < boundary", (out[pos] < B).all(), f"last outcome {out[pos][-1].date()}")
        check(f"h={h}: last eligible decision is B-h-1 days", idx[pos[-1]] == B - pd.Timedelta(days=h + 1), str(idx[pos[-1]].date()))
        check(f"h={h}: label whose outcome == boundary is excluded", not ((out[pos] == B).any()))
        fit, va = q.purged_inner_split(pos, idx, out, 0.7)
        check(f"h={h}: inner fit outcomes < first validation decision", (out[fit] < idx[va[0]]).all())
        check(f"h={h}: inner purge drops exactly h rows", int(len(pos) * 0.7) - len(fit) == h, f"dropped {int(len(pos)*0.7)-len(fit)}")
        last = d.iloc[-h:]
        check(f"h={h}: final h rows have no label", last.fwd_ret.isna().all())


def test_theta_scope():
    fwd = np.array([0.01, -0.01, 0.02, -0.02, 5.0])
    th = q.theta_from(fwd, np.array([0, 1, 2, 3]), 0.5)
    check("theta uses only the given training rows (outlier in row 4 ignored)", abs(th - 0.5 * np.std(fwd[:4])) < 1e-12)

# ------------------------------------------------------------------------- simulator

def _sim_frame(opens, highs, lows, closes, atr=0.05):
    n = len(opens)
    idx = pd.date_range("2026-01-01", periods=n)
    d = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes, "atr_pct": atr,
                      "rsi14": 50.0, "pd_pos": 0.5, "mr_z40": 0.0}, index=idx)
    for c in ["amd_bull", "dist_up", "amd_bear", "dist_down", "mss_up", "liq_wk_low", "fvg_bull",
              "mss_down", "liq_wk_high", "fvg_bear"]:
        d[c] = 0
    return d


def _preds(d, labels):
    eye = {"S": [0.8, 0.1, 0.1], "H": [0.1, 0.8, 0.1], "B": [0.1, 0.1, 0.8]}
    return pd.DataFrame([eye[x] for x in labels], index=d.index[:len(labels)], columns=["p_sell", "p_hold", "p_buy"])


def test_simulator():
    fee, slip, I = 0.001, 0.0005, 1_000_000.0
    # no trade
    d = _sim_frame([100] * 5, [101] * 5, [99] * 5, [100] * 5)
    eq, log, s = q.simulate(_preds(d, "HHHH"), d, 1.0, mode="NN")
    check("no trade: equity constant, no fees", (eq == I).all() and s["fees_usd"] == 0 and s["executions"] == 0)
    # buy then hold: atr 5% -> stop 10% -> frac = min(0.5, 0.02/0.10)=0.2
    d = _sim_frame([100, 110, 120, 120], [111, 121, 121, 121], [99, 109, 119, 119], [105, 115, 120, 120])
    eq, log, s = q.simulate(_preds(d, "BHH"), d, 1.0, mode="NN")
    fill = 110 * (1 + slip); qty = 0.2 * I / (fill * (1 + fee))
    check("buy fills at next open x(1+slip), size = 2%/stop", abs(log.qty.iloc[0] - qty) < 1e-9 and log.fill_date.iloc[0] == d.index[1])
    check("buy-then-hold equity marked at fill-day close", abs(eq.iloc[1] - (0.8 * I + qty * 115)) < 1e-6)
    check("buy fee booked", abs(s["fees_usd"] - qty * fill * fee) < 1e-6)
    # second BUY adds to position (documented original behaviour)
    eq2, log2, _ = q.simulate(_preds(d, "BBH"), d, 1.0, mode="NN")
    check("repeated BUY pyramids (original rule, flagged M5)", (log2.executed == "BUY").sum() == 2)
    # sell
    eq, log, s = q.simulate(_preds(d, "BSH"), d, 1.0, mode="NN")
    proceeds = qty * 120 * (1 - slip) * (1 - fee)
    check("sell at next open x(1-slip) minus fee", abs(log.cash.iloc[1] - (0.8 * I + proceeds)) < 1e-6 and log.units.iloc[1] == 0)
    # stop hit inside the day (open above stop)
    d = _sim_frame([100, 100, 100, 100], [101, 101, 101, 101], [99, 99, 85, 99], [100, 100, 95, 100])
    eq, log, s = q.simulate(_preds(d, "BHH"), d, 1.0, mode="NN")
    entry = 100 * (1 + slip); stop = entry * 0.9
    st = log[log.executed == "STOP"]
    check("stop hit: fill at stop x(1-slip)", len(st) == 1 and abs(st.price.iloc[0] - stop * (1 - slip)) < 1e-9 and st.fill_date.iloc[0] == d.index[2])
    # gap through stop: open below stop -> fill at open
    d = _sim_frame([100, 100, 80, 80], [101, 101, 81, 81], [99, 99, 79, 79], [100, 100, 80, 80])
    eq, log, s = q.simulate(_preds(d, "BHH"), d, 1.0, mode="NN")
    st = log[log.executed == "STOP"]
    check("gap-through-stop: fill at open x(1-slip), not at stop", len(st) == 1 and abs(st.price.iloc[0] - 80 * (1 - slip)) < 1e-9)
    # same-session stop after entry
    d = _sim_frame([100, 100, 100], [101, 101, 101], [99, 80, 99], [100, 95, 100])
    eq, log, s = q.simulate(_preds(d, "BH"), d, 1.0, mode="NN")
    check("entry-day stop uses the entry session's low (BUY+STOP)", log.executed.iloc[0] == "BUY+STOP")
    # final-day handling: last decision has no next session -> not executed
    d = _sim_frame([100] * 3, [101] * 3, [99] * 3, [100] * 3)
    eq, log, s = q.simulate(_preds(d, "HHB"), d, 1.0, mode="NN")
    check("final decision without next session stays pending", len(log) == 2 and eq.index[-1] == d.index[-1])
    # buy & hold alignment
    d = _sim_frame([100, 110, 120], [111, 121, 121], [99, 109, 119], [105, 115, 120])
    eq, log, s = q.simulate(_preds(d, "HH"), d, 1.0, mode="NN")
    bh = q.buy_hold(eq.index, d)
    check("buy&hold buys at strategy's first fill open; same index", (bh.index == eq.index).all() and abs(bh.iloc[1] - I / (110 * (1 + slip) * (1 + fee)) * 115) < 1e-6)
    # extreme-vol filter honours the explicit argument
    d = _sim_frame([100] * 4, [101] * 4, [99] * 4, [100] * 4, atr=0.10)
    _, lA, _ = q.simulate(_preds(d, "BBB"), d, 0.05, mode="FULL")
    _, lB, _ = q.simulate(_preds(d, "BBB"), d, 0.50, mode="FULL")
    check("judge blocks BUY when atr_pct > explicit atr_extreme", (lA.executed == "HOLD").all() and (lB.executed != "HOLD").any())

# ---------------------------------------------------------------------------- ledger

def test_ledger():
    with tempfile.TemporaryDirectory() as tdir:
        p = os.path.join(tdir, "led.json")
        ch = []
        for i in range(3):
            q.ledger_append(ch, {"i": i, "x": 1.5})
        q.ledger_save_atomic(ch, p)
        re = q.ledger_load(p)
        check("ledger round-trip valid", q.ledger_valid(re)[0] and len(re) == 3)
        tam = copy.deepcopy(re); tam[1]["data"]["x"] += 1
        check("tamper on a COPY detected", not q.ledger_valid(tam)[0])
        check("saved ledger still valid after tamper test", q.ledger_valid(q.ledger_load(p))[0])
        q.ledger_append(re, {"i": 3}); q.ledger_save_atomic(re, p)
        check("append-only resume keeps earlier hashes", q.ledger_load(p)[2]["hash"] == ch[2]["hash"])


if __name__ == "__main__":
    test_feature_causality(); test_pivot_not_early(); test_label_timing_and_purge(); test_theta_scope()
    test_simulator(); test_ledger()
    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} passed")
    sys.exit(1 if n_fail else 0)
