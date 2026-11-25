"""Audited core logic for the QNT/USD research notebook.

Feature formulas, class order, agents, judge and simulator rules are copied from
QNT_Final_Corrected_Research.ipynb (cells 13, 15, 16, 26). Changes vs. the original:
  * labels carry explicit outcome dates; every split is purged on those dates;
  * theta / ATR_EXTREME are fitted on eligible training rows only and passed explicitly;
  * the simulator takes ATR_EXTREME and the price table as arguments (no hidden globals)
    and additionally reports fees, slippage, turnover and a liquidation value.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

CLASSES = ["SELL", "HOLD", "BUY"]  # 0, 1, 2

# ----------------------------------------------------------------------------- data

def load_qnt_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").set_index("Date")
    df = df.drop(columns=["Adj Close"], errors="ignore")
    need = {"Open", "High", "Low", "Close", "Volume"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    if df.index.has_duplicates:
        raise ValueError("Duplicate dates in CSV")
    if df.index.tz is not None:
        raise ValueError("Expected tz-naive daily dates")
    gaps = pd.date_range(df.index.min(), df.index.max(), freq="D").difference(df.index)
    if len(gaps):
        raise ValueError(f"{len(gaps)} missing calendar days, e.g. {list(gaps[:3])}")
    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Non-positive prices")
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ------------------------------------------------------------------------- features
BASE_CORE = ["ret1", "ret5", "atr_pct", "rsi14", "sma_ratio", "vol_chg"]
MR = ["mr_z20", "mr_z40", "mr_ma_gap_5_40", "mr_signal"]
TECH = ["log_ret1", "log_ret5", "log_ret10", "volatility10", "volatility20",
        "volume_ratio20", "volume_z20", "macd_pct", "macd_signal_gap_pct",
        "bb_z20", "range_pct", "close_location", "momentum10", "momentum20"]
BASE = BASE_CORE + MR + TECH
AMD = ["bandwidth", "acc", "sweep_down", "sweep_up", "amd_bull", "amd_bear", "dist_up", "dist_down",
       "days_since_sweep", "sweep_size"]
ICT = ["bos_up", "bos_down", "mss_up", "mss_down", "liq_prev_low", "liq_prev_high", "liq_wk_low",
       "liq_wk_high", "fvg_bull", "fvg_bear", "ob_bull", "ob_bear", "pd_pos"]
ALL_FEATURES = BASE + AMD + ICT


def build_features(df: pd.DataFrame, K: int = 3) -> pd.DataFrame:
    """Verbatim port of notebook cell 13 (without ATR_EXTREME). Uses data <= t only."""
    d = df.copy()
    d["ret1"] = d.Close.pct_change()
    d["ret5"] = d.Close.pct_change(5)
    d["vol_chg"] = d.Volume / d.Volume.rolling(20).mean() - 1
    tr = pd.concat([d.High - d.Low, (d.High - d.Close.shift()).abs(), (d.Low - d.Close.shift()).abs()], axis=1).max(axis=1)
    atr_abs = tr.rolling(14).mean()
    d["atr_pct"] = atr_abs / d.Close
    delta = d.Close.diff()
    d["rsi14"] = 100 - 100 / (1 + delta.clip(lower=0).rolling(14).mean() / (-delta.clip(upper=0)).rolling(14).mean())
    d["sma_ratio"] = d.Close / d.Close.rolling(20).mean() - 1
    d["log_ret1"] = np.log(d["Close"] / d["Close"].shift(1))
    d["log_ret5"] = np.log(d["Close"] / d["Close"].shift(5))
    d["log_ret10"] = np.log(d["Close"] / d["Close"].shift(10))
    d["volatility10"] = d["log_ret1"].rolling(10, min_periods=10).std()
    d["volatility20"] = d["log_ret1"].rolling(20, min_periods=20).std()
    vm, vs = d["Volume"].rolling(20, min_periods=20).mean(), d["Volume"].rolling(20, min_periods=20).std()
    d["volume_ratio20"] = d["Volume"] / vm.replace(0, np.nan)
    d["volume_z20"] = (d["Volume"] - vm) / vs.replace(0, np.nan)
    e12 = d["Close"].ewm(span=12, adjust=False, min_periods=12).mean()
    e26 = d["Close"].ewm(span=26, adjust=False, min_periods=26).mean()
    macd = e12 - e26
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_pct"] = macd / d["Close"]
    d["macd_signal_gap_pct"] = (macd - sig) / d["Close"]
    bm, bs = d["Close"].rolling(20, min_periods=20).mean(), d["Close"].rolling(20, min_periods=20).std()
    d["bb_z20"] = (d["Close"] - bm) / bs.replace(0, np.nan)
    d["range_pct"] = (d["High"] - d["Low"]) / d["Close"]
    d["close_location"] = ((d["Close"] - d["Low"]) / (d["High"] - d["Low"]).replace(0, np.nan)).clip(0, 1)
    d["momentum10"] = d["Close"] / d["Close"].shift(10) - 1
    d["momentum20"] = d["Close"] / d["Close"].shift(20) - 1
    # AMD
    d["rng_high"] = d.High.shift(1).rolling(10).max()
    d["rng_low"] = d.Low.shift(1).rolling(10).min()
    d["rng_mid"] = (d.rng_high + d.rng_low) / 2
    d["bandwidth"] = (d.rng_high - d.rng_low) / d.rng_mid
    d["acc"] = (d.bandwidth < d.bandwidth.rolling(90).quantile(0.4)).astype(int)
    d["sweep_down"] = ((d.Low < d.rng_low) & (d.Close > d.rng_low)).astype(int)
    d["sweep_up"] = ((d.High > d.rng_high) & (d.Close < d.rng_high)).astype(int)
    d["amd_bull"] = ((d.acc == 1) & (d.sweep_down == 1)).astype(int)
    d["amd_bear"] = ((d.acc == 1) & (d.sweep_up == 1)).astype(int)
    d["dist_up"] = ((d.amd_bull.rolling(4).max() == 1) & (d.Close > d.rng_mid)).astype(int)
    d["dist_down"] = ((d.amd_bear.rolling(4).max() == 1) & (d.Close < d.rng_mid)).astype(int)
    sweep_any = (d.sweep_down + d.sweep_up) > 0
    d["days_since_sweep"] = d.groupby(sweep_any.cumsum()).cumcount().clip(upper=30)
    d["sweep_size"] = np.where(d.sweep_down == 1, d.rng_low - d.Low,
                               np.where(d.sweep_up == 1, d.High - d.rng_high, 0.0)) / atr_abs
    # ICT (pivot confirmed K bars later)
    is_sh = d.High == d.High.rolling(2 * K + 1, center=True).max()
    is_sl = d.Low == d.Low.rolling(2 * K + 1, center=True).min()
    d["last_sh"] = d.High.shift(K).where(is_sh.shift(K, fill_value=False)).ffill()
    d["last_sl"] = d.Low.shift(K).where(is_sl.shift(K, fill_value=False)).ffill()
    d["bos_up"] = ((d.Close > d.last_sh.shift(1)) & (d.Close.shift(1) <= d.last_sh.shift(1))).astype(int)
    d["bos_down"] = ((d.Close < d.last_sl.shift(1)) & (d.Close.shift(1) >= d.last_sl.shift(1))).astype(int)
    brk = pd.Series(np.where(d.bos_up == 1, 1.0, np.where(d.bos_down == 1, -1.0, np.nan)), index=d.index)
    trend = brk.ffill().fillna(0)
    d["mss_up"] = ((d.bos_up == 1) & (trend.shift(1) == -1)).astype(int)
    d["mss_down"] = ((d.bos_down == 1) & (trend.shift(1) == 1)).astype(int)
    d["liq_prev_low"] = ((d.Low < d.Low.shift(1)) & (d.Close > d.Low.shift(1))).astype(int)
    d["liq_prev_high"] = ((d.High > d.High.shift(1)) & (d.Close < d.High.shift(1))).astype(int)
    wk_hi, wk_lo = d.High.shift(1).rolling(7).max(), d.Low.shift(1).rolling(7).min()
    d["liq_wk_high"] = ((d.High > wk_hi) & (d.Close < wk_hi)).astype(int)
    d["liq_wk_low"] = ((d.Low < wk_lo) & (d.Close > wk_lo)).astype(int)
    d["fvg_bull"] = (d.Low > d.High.shift(2)).astype(int)
    d["fvg_bear"] = (d.High < d.Low.shift(2)).astype(int)
    d["ob_bull"] = ((d.ret1 > 1.5 * d.atr_pct.shift(1)) & (d.Close.shift(1) < d.Open.shift(1))).astype(int)
    d["ob_bear"] = ((d.ret1 < -1.5 * d.atr_pct.shift(1)) & (d.Close.shift(1) > d.Open.shift(1))).astype(int)
    d["pd_pos"] = ((d.Close - d.last_sl) / (d.last_sh - d.last_sl)).clip(-0.5, 1.5)
    # Mean reversion
    lc = np.log(d["Close"].where(d["Close"] > 0))
    m5, m20, m40 = (lc.rolling(w, min_periods=w).mean() for w in (5, 20, 40))
    s20, s40 = lc.rolling(20, min_periods=20).std(), lc.rolling(40, min_periods=40).std()
    d["mr_z20"] = (lc - m20) / s20.replace(0, np.nan)
    d["mr_z40"] = (lc - m40) / s40.replace(0, np.nan)
    d["mr_ma_gap_5_40"] = (m5 - m40) / s40.replace(0, np.nan)
    d["mr_signal"] = np.select([d["mr_z40"] <= -1.0, d["mr_z40"] >= 1.0], [1, -1], default=0).astype(int)
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=ALL_FEATURES)
    return d


def add_labels(d: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """fwd_ret[t] = Close[t+h]/Close[t]-1 and its explicit outcome date (row t+h)."""
    d = d.copy()
    d["fwd_ret"] = d.Close.shift(-horizon) / d.Close - 1
    d["outcome_date"] = pd.Series(d.index, index=d.index).shift(-horizon)
    return d

# --------------------------------------------------------------------------- splits

def make_windows(X, lb: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if lb < 1 or X.ndim != 2 or len(X) < lb:
        raise ValueError("bad lookback / matrix")
    return np.stack([X[i - lb + 1:i + 1].ravel() for i in range(lb - 1, len(X))])


def windowed(d: pd.DataFrame, features, lb: int):
    """Return (Xw, decision dates, fwd, outcome dates) aligned to the window's last row."""
    Xw = make_windows(d[features].values, lb)
    idx = d.index[lb - 1:]
    fwd = d["fwd_ret"].values[lb - 1:]
    out = pd.DatetimeIndex(d["outcome_date"].values[lb - 1:])
    return Xw, idx, fwd, out


def eligible_before(idx, fwd, outcome, boundary) -> np.ndarray:
    """Positions whose decision AND full outcome are strictly before `boundary`."""
    boundary = pd.Timestamp(boundary)
    ok = (idx < boundary) & np.isfinite(fwd) & pd.notna(outcome) & (outcome < boundary)
    return np.where(ok)[0]


def purged_inner_split(pos: np.ndarray, idx, outcome, frac: float = 0.85):
    """Chronological fit/validation split; fit rows must have outcome < first validation date."""
    pos = np.asarray(pos)
    cut = int(len(pos) * frac)
    va = pos[cut:]
    if len(va) == 0:
        raise ValueError("empty validation split")
    v0 = idx[va[0]]
    fit = pos[:cut][np.asarray(outcome[pos[:cut]] < v0)]
    return fit, va


def theta_from(fwd, pos, mult: float = 0.5) -> float:
    return float(mult * np.nanstd(fwd[pos]))


def labels_from(fwd, theta: float) -> np.ndarray:
    return np.where(fwd > theta, 2, np.where(fwd < -theta, 0, 1))

# ---------------------------------------------------------------------------- model

def build_model(n_in, dropout=0.3, l2=1e-3, lr=1e-3, opt="adam"):
    """Same MLP as notebook cell 16."""
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers
    h1 = int(np.clip(round(2 / 3 * n_in + 3), 16, 64)); h2 = max(8, h1 // 2)
    m = keras.Sequential([layers.Input(shape=(n_in,)),
                          layers.Dense(h1, activation="relu", kernel_regularizer=regularizers.l2(l2)),
                          layers.Dropout(dropout), layers.Dense(h2, activation="relu"),
                          layers.Dense(3, activation="softmax")])
    opts = {"adam": lambda: keras.optimizers.Adam(lr), "sgd": lambda: keras.optimizers.SGD(lr),
            "sgd_momentum": lambda: keras.optimizers.SGD(lr, momentum=0.9)}
    m.compile(optimizer=opts[opt](), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def class_weights(y):
    from sklearn.utils.class_weight import compute_class_weight
    cls = np.unique(y)
    return {int(c): float(w) for c, w in zip(cls, compute_class_weight("balanced", classes=cls, y=y))}

# ----------------------------------------------------------------- agents / judge
PROB_ACT, MIN_TOP_PROB = 0.50, 0.40


def make_ctx(r, prow, atr_extreme):
    return {"p": {"SELL": float(prow.p_sell), "HOLD": float(prow.p_hold), "BUY": float(prow.p_buy)},
            "amd_bull": bool(r.amd_bull or r.dist_up), "amd_bear": bool(r.amd_bear or r.dist_down),
            "ict_bull": bool(r.mss_up or r.liq_wk_low or (r.fvg_bull and r.pd_pos < 0.5)),
            "ict_bear": bool(r.mss_down or r.liq_wk_high or (r.fvg_bear and r.pd_pos > 0.5)),
            "mr_bull": bool(r.mr_z40 <= -1.0), "mr_bear": bool(r.mr_z40 >= 1.0),
            "rsi": float(r.rsi14), "atr": float(r.atr_pct), "extreme_vol": bool(r.atr_pct > atr_extreme)}


def buy_agent(c):
    s = 100 * c["p"]["BUY"] + 15 * c["amd_bull"] + 10 * c["ict_bull"] + 8 * c["mr_bull"] - 15 * (c["rsi"] > 75) - 20 * c["extreme_vol"]
    return {"stance": "BUY", "strength": float(np.clip(s, 0, 100))}


def sell_agent(c):
    s = 100 * c["p"]["SELL"] + 15 * c["amd_bear"] + 10 * c["ict_bear"] + 8 * c["mr_bear"] - 15 * (c["rsi"] < 25)
    return {"stance": "SELL", "strength": float(np.clip(s, 0, 100))}


def hold_agent(c):
    quiet = not (c["amd_bull"] or c["amd_bear"] or c["ict_bull"] or c["ict_bear"])
    s = 100 * c["p"]["HOLD"] + 15 * quiet + 20 * c["extreme_vol"]
    return {"stance": "HOLD", "strength": float(np.clip(s, 0, 100))}


def judge(c, b, s, h, cash, units):
    p = c["p"]
    if max(p.values()) < MIN_TOP_PROB:
        return "HOLD", 50.0, "Network conviction below the minimum."
    cand = max([("BUY", b["strength"]), ("SELL", s["strength"]), ("HOLD", h["strength"])], key=lambda x: x[1])[0]
    if cand == "BUY" and cash > 0 and not c["extreme_vol"] and not (c["amd_bear"] or c["ict_bear"]) \
            and (c["amd_bull"] or c["ict_bull"] or p["BUY"] >= PROB_ACT):
        return "BUY", b["strength"], "BUY case strongest with support."
    if cand == "SELL" and units > 0 and not (c["amd_bull"] or c["ict_bull"]) \
            and (c["amd_bear"] or c["ict_bear"] or p["SELL"] >= PROB_ACT):
        return "SELL", s["strength"], "SELL case strongest with support."
    return "HOLD", h["strength"], "Rules not met, or HOLD case strongest."


def decide(mode, c, cash, units):
    p = c["p"]
    if mode == "NN":
        a = max(p, key=p.get)
        return ("BUY" if a == "BUY" and cash > 0 else "SELL" if a == "SELL" and units > 0 else "HOLD"), ""
    if mode == "AMD":
        return ("BUY" if c["amd_bull"] and cash > 0 else "SELL" if c["amd_bear"] and units > 0 else "HOLD"), ""
    dec, _, why = judge(c, buy_agent(c), sell_agent(c), hold_agent(c), cash, units)
    return dec, why

# ------------------------------------------------------------------------ simulator
SIM_DEFAULTS = dict(initial=1_000_000.0, fee=0.001, slippage=0.0005, buy_frac=0.5,
                    use_stop=True, use_atr_sizing=True, stop_atr_mult=2.0, risk_pct=0.02)


def stop_pct(atr_pct, mult=2.0):
    return float(np.clip(mult * atr_pct, 0.03, 0.20))


def simulate(preds: pd.DataFrame, d: pd.DataFrame, atr_extreme: float, mode="FULL", **kw):
    """Notebook cell 26 rules. Decision at close t; fill at open t+1; stop vs low of t+1.

    Long/cash only; repeated BUY signals add to the position (as in the original).
    Returns (equity Series incl. initial point, trades DataFrame, summary dict).
    """
    p = {**SIM_DEFAULTS, **kw}
    fee, slip = p["fee"], p["slippage"]
    cash, units, cost, entry, stop = p["initial"], 0.0, 0.0, 0.0, 0.0
    fees_paid = slip_cost = turnover = 0.0
    eq, pnl, log = {}, [], []
    for dt, prow in preds.iterrows():
        pos = d.index.get_loc(dt)
        if pos + 1 >= len(d):
            break  # no next session yet: decision stays pending
        r, nxt = d.iloc[pos], d.iloc[pos + 1]
        if not eq:
            eq[dt] = cash + units * float(r.Close)  # initial point at first decision close
        c = make_ctx(r, prow, atr_extreme)
        signal, why = decide(mode, c, cash, units)
        open_px, ex, qty, px = float(nxt.Open), "HOLD", 0.0, float(nxt.Open)
        if signal == "BUY" and cash > 0:
            sp = stop_pct(r.atr_pct, p["stop_atr_mult"])
            frac = min(p["buy_frac"], p["risk_pct"] / sp) if p["use_atr_sizing"] else p["buy_frac"]
            spend = cash * frac
            fill_px = open_px * (1 + slip)
            qty = spend / (fill_px * (1 + fee))
            fees_paid += qty * fill_px * fee; slip_cost += qty * open_px * slip; turnover += spend
            px = fill_px
            entry = (entry * units + px * qty) / (units + qty)
            units += qty; cash -= spend; cost += spend; stop = entry * (1 - sp); ex = "BUY"
        elif signal == "SELL" and units > 0:
            qty = units; fill_px = open_px * (1 - slip)
            gross = units * fill_px
            proceeds = gross * (1 - fee); pnl.append(proceeds - cost); px = fill_px
            fees_paid += gross * fee; slip_cost += units * open_px * slip; turnover += gross
            cash += proceeds; units, cost = 0.0, 0.0; ex = "SELL"
        if p["use_stop"] and units > 0 and float(nxt.Low) <= stop:
            raw = min(open_px, stop); xp = raw * (1 - slip)
            gross = units * xp
            proceeds = gross * (1 - fee); pnl.append(proceeds - cost)
            fees_paid += gross * fee; slip_cost += units * raw * slip; turnover += gross
            cash += proceeds; qty = units; units, cost = 0.0, 0.0; px = xp
            ex = ex + "+STOP" if ex != "HOLD" else "STOP"
        after = cash + units * float(nxt.Close)
        eq[nxt.name] = after
        log.append({"decision_date": dt, "fill_date": nxt.name, "signal": signal, "executed": ex,
                    "p_sell": c["p"]["SELL"], "p_hold": c["p"]["HOLD"], "p_buy": c["p"]["BUY"],
                    "qty": qty, "price": px, "stop": stop if units > 0 else np.nan,
                    "cash": cash, "units": units, "equity": after, "reason": why})
    eq = pd.Series(eq, dtype=float)
    log = pd.DataFrame(log)
    last_close = float(d.Close.loc[eq.index[-1]]) if len(eq) else np.nan
    liq = cash + units * last_close * (1 - slip) * (1 - fee) if len(eq) else np.nan
    summary = {"fees_usd": fees_paid, "slippage_usd": slip_cost, "turnover_usd": turnover,
               "open_units": units, "cash": cash, "liquidation_value": liq,
               "closed_trades": len(pnl), "win_rate_%": 100 * np.mean([x > 0 for x in pnl]) if pnl else np.nan,
               "executions": int((log.executed != "HOLD").sum()) if len(log) else 0}
    return eq, log, summary


def equity_metrics(eq: pd.Series, initial=1_000_000.0):
    ret = eq.pct_change().dropna()
    return {"start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), "final_usd": float(eq.iloc[-1]),
            "return_%": float((eq.iloc[-1] / initial - 1) * 100),
            "max_dd_%": float((eq / eq.cummax() - 1).min() * 100),
            "sharpe_ann365": float(ret.mean() / ret.std() * np.sqrt(365)) if ret.std() > 0 else np.nan}


def buy_hold(eq_index, d, initial=1_000_000.0, fee=0.001, slippage=0.0005):
    """Buy at the strategy's first fill open (eq_index[1]); same valuation dates as the strategy."""
    first_fill = eq_index[1]
    u = initial / (float(d.Open.loc[first_fill]) * (1 + slippage) * (1 + fee))
    s = u * d.Close.loc[eq_index[1:]]
    return pd.concat([pd.Series([initial], index=[eq_index[0]]), s])

# --------------------------------------------------------------------------- ledger

def _block_hash(b):
    return hashlib.sha256(json.dumps({k: b[k] for k in ("index", "data", "prev_hash")},
                                     sort_keys=True, default=str).encode()).hexdigest()


def ledger_load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        chain = json.load(f)
    ok, msg = ledger_valid(chain)
    if not ok:
        raise ValueError(f"Ledger {path} invalid: {msg}")
    return chain


def ledger_valid(chain):
    for i, b in enumerate(chain):
        if b["index"] != i:
            return False, f"Block {i} index mismatch"
        if b["hash"] != _block_hash(b):
            return False, f"Block {i} content was modified"
        if b["prev_hash"] != (chain[i - 1]["hash"] if i else "0" * 64):
            return False, f"Block {i} link is broken"
    return True, "Chain is valid"


def ledger_append(chain, data):
    b = {"index": len(chain), "data": data, "prev_hash": chain[-1]["hash"] if chain else "0" * 64}
    b["hash"] = _block_hash(b)
    chain.append(b)
    return b


def ledger_save_atomic(chain, path):
    ok, msg = ledger_valid(chain)
    if not ok:
        raise ValueError(msg)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(chain, f, indent=2, default=str)
    os.replace(tmp, path)
