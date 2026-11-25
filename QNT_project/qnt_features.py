import numpy as np
import pandas as pd

BASE_CORE = ["ret1", "ret5", "atr_pct", "rsi14", "sma_ratio", "vol_chg"]
MR = ["mr_z20", "mr_z40", "mr_ma_gap_5_40", "mr_signal"]
TECH = [
    "log_ret1", "log_ret5", "log_ret10", "volatility10", "volatility20",
    "volume_ratio20", "volume_z20", "macd_pct", "macd_signal_gap_pct",
    "bb_z20", "range_pct", "close_location", "momentum10", "momentum20"
]
BASE = BASE_CORE + MR + TECH
AMD = [
    "bandwidth", "acc", "sweep_down", "sweep_up", "amd_bull", "amd_bear",
    "dist_up", "dist_down", "days_since_sweep", "sweep_size"
]
ICT = [
    "bos_up", "bos_down", "mss_up", "mss_down", "liq_prev_low",
    "liq_prev_high", "liq_wk_low", "liq_wk_high", "fvg_bull", "fvg_bear",
    "ob_bull", "ob_bear", "pd_pos"
]
ALL_FEATURES = BASE + AMD + ICT

def load_ohlcv(path):
    raw = pd.read_csv(path)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.columns = [str(c).strip() for c in raw.columns]
    if "Date" in raw.columns:
        raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce", utc=True).dt.tz_localize(None)
        raw = raw.dropna(subset=["Date"]).set_index("Date")
    else:
        raw.index = pd.to_datetime(raw.index, errors="coerce", utc=True).tz_localize(None)
    raw = raw.drop(columns=["Adj Close", "Adj_Close", "index"], errors="ignore")
    raw.columns = [str(c).title() for c in raw.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing required OHLCV columns: {missing}")
    raw = raw[required].apply(pd.to_numeric, errors="coerce")
    raw = raw[~raw.index.isna()].sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    if (raw[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive.")
    if (raw["High"] < raw[["Open", "Close", "Low"]].max(axis=1)).any():
        raise ValueError("Invalid candle: High is below another OHLC value.")
    if (raw["Low"] > raw[["Open", "Close", "High"]].min(axis=1)).any():
        raise ValueError("Invalid candle: Low is above another OHLC value.")
    return raw

def build_features(df):
    """Feature formulas transcribed from the QNT notebook; uses current/past candles only."""
    d = df.copy()
    d["ret1"] = d.Close.pct_change()
    d["ret5"] = d.Close.pct_change(5)
    d["vol_chg"] = d.Volume / d.Volume.rolling(20).mean() - 1

    tr = pd.concat([
        d.High-d.Low,
        (d.High-d.Close.shift()).abs(),
        (d.Low-d.Close.shift()).abs()
    ], axis=1).max(axis=1)
    atr_abs = tr.rolling(14).mean()
    d["atr_pct"] = atr_abs / d.Close

    delta = d.Close.diff()
    d["rsi14"] = 100 - 100/(1 + delta.clip(lower=0).rolling(14).mean() /
                              (-delta.clip(upper=0)).rolling(14).mean())
    d["sma_ratio"] = d.Close / d.Close.rolling(20).mean() - 1

    d["log_ret1"] = np.log(d.Close / d.Close.shift(1))
    d["log_ret5"] = np.log(d.Close / d.Close.shift(5))
    d["log_ret10"] = np.log(d.Close / d.Close.shift(10))
    d["volatility10"] = d.log_ret1.rolling(10, min_periods=10).std()
    d["volatility20"] = d.log_ret1.rolling(20, min_periods=20).std()

    vol_mean20 = d.Volume.rolling(20, min_periods=20).mean()
    vol_std20 = d.Volume.rolling(20, min_periods=20).std()
    d["volume_ratio20"] = d.Volume / vol_mean20.replace(0, np.nan)
    d["volume_z20"] = (d.Volume - vol_mean20) / vol_std20.replace(0, np.nan)

    ema12 = d.Close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = d.Close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_pct"] = macd / d.Close
    d["macd_signal_gap_pct"] = (macd - macd_signal) / d.Close

    bb_mid = d.Close.rolling(20, min_periods=20).mean()
    bb_std = d.Close.rolling(20, min_periods=20).std()
    d["bb_z20"] = (d.Close - bb_mid) / bb_std.replace(0, np.nan)
    d["range_pct"] = (d.High - d.Low) / d.Close
    d["close_location"] = ((d.Close-d.Low)/(d.High-d.Low).replace(0, np.nan)).clip(0, 1)
    d["momentum10"] = d.Close / d.Close.shift(10) - 1
    d["momentum20"] = d.Close / d.Close.shift(20) - 1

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
    d["sweep_size"] = np.where(
        d.sweep_down == 1, d.rng_low-d.Low,
        np.where(d.sweep_up == 1, d.High-d.rng_high, 0.0)
    ) / atr_abs

    # ICT daily-compatible swings (confirmed only after K=3 bars)
    K = 3
    is_sh = d.High == d.High.rolling(2*K+1, center=True).max()
    is_sl = d.Low == d.Low.rolling(2*K+1, center=True).min()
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
    d["ob_bull"] = ((d.ret1 > 1.5*d.atr_pct.shift(1)) & (d.Close.shift(1) < d.Open.shift(1))).astype(int)
    d["ob_bear"] = ((d.ret1 < -1.5*d.atr_pct.shift(1)) & (d.Close.shift(1) > d.Open.shift(1))).astype(int)
    d["pd_pos"] = ((d.Close-d.last_sl)/(d.last_sh-d.last_sl)).clip(-0.5, 1.5)

    # QNT mean reversion
    log_close = np.log(d.Close.where(d.Close > 0))
    mean5 = log_close.rolling(5, min_periods=5).mean()
    mean20 = log_close.rolling(20, min_periods=20).mean()
    mean40 = log_close.rolling(40, min_periods=40).mean()
    std20 = log_close.rolling(20, min_periods=20).std()
    std40 = log_close.rolling(40, min_periods=40).std()
    d["mr_z20"] = (log_close-mean20)/std20.replace(0, np.nan)
    d["mr_z40"] = (log_close-mean40)/std40.replace(0, np.nan)
    d["mr_ma_gap_5_40"] = (mean5-mean40)/std40.replace(0, np.nan)
    d["mr_signal"] = np.select(
        [d.mr_z40 <= -1.0, d.mr_z40 >= 1.0], [1, -1], default=0
    ).astype(int)

    d["fwd_ret"] = d.Close.shift(-1)/d.Close - 1
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=ALL_FEATURES)
    return d
