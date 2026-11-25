import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from qnt_features import load_ohlcv, build_features

INITIAL = 1_000_000.0
FEE = 0.001
SLIPPAGE = 0.0005
BUY_FRACTION = 0.50
STOP_ATR_MULT = 2.0
RISK_PCT = 0.02
PROB_ACT = 0.50
MIN_TOP_PROB = 0.40
TRAIN_END = pd.Timestamp("2026-09-30")

def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def verify_paper_chain(path):
    """Validate the notebook Ledger schema: index/data/prev_hash/hash."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy your existing blockchain_ledger.json here; "
            "the runner will not silently create or replace it."
        )
    chain = json.loads(path.read_text(encoding="utf-8"))
    fields = ("index", "data", "prev_hash")
    prev = "0" * 64
    for i, block in enumerate(chain):
        if set(fields).difference(block):
            raise ValueError(f"Paper ledger block {i} is missing required fields.")
        if block["index"] != i or block["prev_hash"] != prev:
            raise ValueError(f"Paper ledger link/index error at block {i}. No append performed.")
        body = {k: block[k] for k in fields}
        digest = hashlib.sha256(
            json.dumps(body, sort_keys=True, default=str).encode()
        ).hexdigest()
        if digest != block.get("hash"):
            raise ValueError(f"Paper ledger hash mismatch at block {i}. No append performed.")
        prev = block["hash"]
    return chain

def append_paper_chain(path, data):
    path = Path(path)
    chain = verify_paper_chain(path)
    block = {
        "index": len(chain),
        "data": data,
        "prev_hash": chain[-1]["hash"] if chain else "0" * 64
    }
    block["hash"] = hashlib.sha256(
        json.dumps({k: block[k] for k in ("index", "data", "prev_hash")},
                   sort_keys=True, default=str).encode()
    ).hexdigest()
    chain.append(block)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(chain, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return block["hash"]

def append_project_event(event_type, data, project_ledger_path="project_ledger.json"):
    """Use project_ledger.py only if an existing valid GENESIS chain is present."""
    p = Path(project_ledger_path)
    if not p.exists():
        return "SKIPPED: project_ledger.json not found"
    from project_ledger import Blockchain
    ledger = Blockchain(path=str(p), snapshots=False)
    valid, message = ledger.is_valid()
    if not valid:
        raise ValueError(f"Project ledger invalid ({message}); no event appended.")
    if not ledger.chain or ledger.chain[0].event_type != "GENESIS":
        raise ValueError("Project ledger has no GENESIS block; refusing to append.")
    block = ledger.add_event(event_type, data)
    return block.hash

def load_bundle(bundle_dir):
    bundle_dir = Path(bundle_dir)
    meta_path = bundle_dir / "metadata.json"
    scaler_path = bundle_dir / "scaler.joblib"
    if not meta_path.exists() or not scaler_path.exists():
        raise FileNotFoundError("model_bundle/metadata.json or scaler.joblib is missing.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    models = sorted(bundle_dir.glob("model_*.keras"))
    if len(models) != 5:
        raise ValueError(f"Expected the five-model QNT ensemble; found {len(models)} model files.")
    import tensorflow as tf
    loaded = [tf.keras.models.load_model(p) for p in models]
    scaler = joblib.load(scaler_path)
    return meta, scaler, loaded

def calibrated_probabilities(models, scaler, window, temperature):
    x = np.asarray(window, dtype=float).reshape(1, -1)
    x = scaler.transform(x)
    p = np.mean([m.predict(x, verbose=0)[0] for m in models], axis=0)
    p = np.clip(p, 1e-8, 1.0)
    t = max(float(temperature), 1e-4)
    z = np.log(p) / t
    z -= np.max(z)
    q = np.exp(z)
    q /= q.sum()
    return {"SELL": float(q[0]), "HOLD": float(q[1]), "BUY": float(q[2])}

def make_context(row, probs, atr_extreme):
    return {
        "p": probs,
        "amd_bull": bool(row.amd_bull or row.dist_up),
        "amd_bear": bool(row.amd_bear or row.dist_down),
        "ict_bull": bool(row.mss_up or row.liq_wk_low or (row.fvg_bull and row.pd_pos < 0.5)),
        "ict_bear": bool(row.mss_down or row.liq_wk_high or (row.fvg_bear and row.pd_pos > 0.5)),
        "mr_bull": bool(row.mr_z40 <= -1.0),
        "mr_bear": bool(row.mr_z40 >= 1.0),
        "rsi": float(row.rsi14),
        "atr": float(row.atr_pct),
        "extreme_vol": bool(row.atr_pct > atr_extreme)
    }

def judge_signal(c, cash, units):
    p = c["p"]
    buy_strength = np.clip(
        100*p["BUY"] + 15*c["amd_bull"] + 10*c["ict_bull"] + 8*c["mr_bull"]
        - 15*(c["rsi"] > 75) - 20*c["extreme_vol"], 0, 100
    )
    sell_strength = np.clip(
        100*p["SELL"] + 15*c["amd_bear"] + 10*c["ict_bear"] + 8*c["mr_bear"]
        - 15*(c["rsi"] < 25), 0, 100
    )
    quiet = not (c["amd_bull"] or c["amd_bear"] or c["ict_bull"] or c["ict_bear"])
    hold_strength = np.clip(100*p["HOLD"] + 15*quiet + 20*c["extreme_vol"], 0, 100)

    if max(p.values()) < MIN_TOP_PROB:
        return "HOLD", 50.0, "Network conviction below the minimum."
    candidate = max(
        [("BUY", buy_strength), ("SELL", sell_strength), ("HOLD", hold_strength)],
        key=lambda x: x[1]
    )[0]
    if (candidate == "BUY" and cash > 0 and not c["extreme_vol"]
        and not (c["amd_bear"] or c["ict_bear"])
        and (c["amd_bull"] or c["ict_bull"] or p["BUY"] >= PROB_ACT)):
        return "BUY", float(buy_strength), "BUY case strongest; setup/probability filter passed."
    if (candidate == "SELL" and units > 0
        and not (c["amd_bull"] or c["ict_bull"])
        and (c["amd_bear"] or c["ict_bear"] or p["SELL"] >= PROB_ACT)):
        return "SELL", float(sell_strength), "SELL case strongest; setup/probability filter passed."
    return "HOLD", float(hold_strength), "Rules not met, or HOLD case strongest."

def init_db(conn):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS account (
      id INTEGER PRIMARY KEY CHECK(id=1),
      cash REAL NOT NULL, units REAL NOT NULL, cost_basis REAL NOT NULL,
      entry_price REAL NOT NULL, stop_price REAL NOT NULL,
      pending_signal TEXT NOT NULL, pending_date TEXT,
      pending_probs TEXT, pending_atr_pct REAL,
      last_decision_date TEXT
    );
    CREATE TABLE IF NOT EXISTS decisions (
      date TEXT PRIMARY KEY, signal TEXT NOT NULL, confidence REAL,
      probabilities TEXT NOT NULL, reason TEXT NOT NULL,
      model_version TEXT, trained_through TEXT
    );
    CREATE TABLE IF NOT EXISTS fills (
      id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT NOT NULL,
      decision_date TEXT, side TEXT NOT NULL, quantity REAL NOT NULL,
      price REAL NOT NULL, fee REAL NOT NULL, reason TEXT,
      cash_after REAL NOT NULL, units_after REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS equity (
      date TEXT PRIMARY KEY, close REAL NOT NULL, cash REAL NOT NULL,
      units REAL NOT NULL, equity REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS engine_runs (
      id INTEGER PRIMARY KEY AUTOINCREMENT, ran_at_utc TEXT NOT NULL,
      latest_candle TEXT, status TEXT NOT NULL, details TEXT
    );
    """)
    # Small schema migration for databases created by an earlier package revision.
    account_cols = {r[1] for r in conn.execute("PRAGMA table_info(account)").fetchall()}
    if "pending_atr_pct" not in account_cols:
        conn.execute("ALTER TABLE account ADD COLUMN pending_atr_pct REAL")
    row = conn.execute("SELECT id FROM account WHERE id=1").fetchone()
    if row is None:
        conn.execute(
            """INSERT INTO account
            (id,cash,units,cost_basis,entry_price,stop_price,pending_signal,
             pending_date,pending_probs,pending_atr_pct,last_decision_date)
            VALUES (1,?,0,0,0,0,'HOLD',NULL,NULL,NULL,NULL)""", (INITIAL,)
        )
    conn.commit()

def process_open_and_stop(conn, dt, row, fee=FEE, slippage=SLIPPAGE):
    state = conn.execute("SELECT * FROM account WHERE id=1").fetchone()
    cols = [x[1] for x in conn.execute("PRAGMA table_info(account)").fetchall()]
    s = dict(zip(cols, state))
    cash, units = float(s["cash"]), float(s["units"])
    cost, entry, stop = float(s["cost_basis"]), float(s["entry_price"]), float(s["stop_price"])
    pending = s["pending_signal"]
    decision_date = s["pending_date"]
    decision_atr_pct = float(s["pending_atr_pct"] or row.atr_pct)
    op, lo, cl = float(row.Open), float(row.Low), float(row.Close)
    fills = []

    if pending == "BUY" and cash > 0:
        # Match the notebook: stop distance is based on the decision candle's ATR%.
        stop_pct = float(np.clip(STOP_ATR_MULT * decision_atr_pct, 0.03, 0.20))
        fraction = min(BUY_FRACTION, RISK_PCT / stop_pct)
        spend = cash * fraction
        fill_px = op * (1 + slippage)
        qty = spend / (fill_px * (1 + fee))
        entry = (entry*units + fill_px*qty)/(units+qty)
        units += qty
        cash -= spend
        cost += spend
        stop = entry * (1-stop_pct)
        fills.append(("BUY", qty, fill_px, spend*fee/(1+fee), "next-open paper fill", decision_date))

    elif pending == "SELL" and units > 0:
        fill_px = op * (1-slippage)
        proceeds = units * fill_px * (1-fee)
        qty = units
        cash += proceeds
        fills.append(("SELL", qty, fill_px, qty*fill_px*fee, "next-open paper fill", decision_date))
        units, cost, entry, stop = 0.0, 0.0, 0.0, 0.0

    if units > 0 and stop > 0 and lo <= stop:
        stop_fill = min(op, stop) * (1-slippage)
        qty = units
        proceeds = qty * stop_fill * (1-fee)
        cash += proceeds
        fills.append(("STOP", qty, stop_fill, qty*stop_fill*fee, "simulated protective stop", decision_date))
        units, cost, entry, stop = 0.0, 0.0, 0.0, 0.0

    for side, qty, px, fee_paid, reason, ddate in fills:
        conn.execute(
            """INSERT INTO fills(date,decision_date,side,quantity,price,fee,reason,cash_after,units_after)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (str(dt.date()), ddate, side, qty, px, fee_paid, reason, cash, units)
        )

    conn.execute("""UPDATE account SET cash=?,units=?,cost_basis=?,entry_price=?,stop_price=?,
                 pending_signal='HOLD',pending_date=NULL,pending_probs=NULL,
                 pending_atr_pct=NULL WHERE id=1""",
                 (cash, units, cost, entry, stop))
    return fills, cash, units, cost, entry, stop

def run_daily(csv_path="QNT_USD_1D_clean_New.csv",
              bundle_dir="model_bundle",
              db_path="qnt_paper.db",
              paper_ledger_path="blockchain_ledger.json",
              project_ledger_path="project_ledger.json",
              require_paper_ledger=True):
    raw = load_ohlcv(csv_path)
    if len(raw) < 250:
        raise ValueError("Not enough raw OHLCV history.")
    # Daily date labels represent completed UTC calendar candles. Never use today's in-progress candle.
    today_utc = pd.Timestamp.now(tz="UTC").date()
    if raw.index[-1].date() >= today_utc:
        raise ValueError(
            f"Latest CSV candle is {raw.index[-1].date()}, which is not yet a completed UTC day. "
            "Wait for the daily updater to confirm the finalized candle."
        )

    d = build_features(raw)
    if d.empty:
        raise ValueError("Feature calculation produced no valid rows.")

    meta, scaler, models = load_bundle(bundle_dir)
    features = meta["features"]
    lookback = int(meta["lookback"])
    trained_through = pd.Timestamp(meta["trained_through"]).date()
    if trained_through > d.index[-1].date():
        raise ValueError("Model metadata is trained beyond the dataset date; check bundle/CSV alignment.")
    if lookback < 1 or len(d) < lookback:
        raise ValueError("Not enough valid feature rows for model lookback.")
    missing = [f for f in features if f not in d.columns]
    if missing:
        raise ValueError(f"Bundle features are absent from computed data: {missing}")
    if require_paper_ledger:
        verify_paper_chain(paper_ledger_path)

    atr_extreme = float(meta.get("atr_extreme", d.loc[d.index < TRAIN_END, "atr_pct"].quantile(0.95)))
    if not np.isfinite(atr_extreme):
        raise ValueError("Could not determine ATR_EXTREME from model metadata/training history.")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    init_db(conn)
    last = conn.execute("SELECT last_decision_date FROM account WHERE id=1").fetchone()[0]
    if last is None:
        # First launch: start from latest completed candle; do not replay old history.
        new_dates = [d.index[-1]]
    else:
        new_dates = list(d.index[d.index > pd.Timestamp(last)])

    if not new_dates:
        conn.execute("INSERT INTO engine_runs(ran_at_utc,latest_candle,status,details) VALUES(?,?,?,?)",
                     (utc_now(), str(d.index[-1].date()), "NOOP", "No new completed candle."))
        conn.commit()
        conn.close()
        return {"status": "NOOP", "latest_candle": str(d.index[-1].date()), "new_decisions": 0}

    results = []
    for dt in new_dates:
        row = d.loc[dt]
        fills = []
        if last is not None:
            fills, cash, units, cost, entry, stop = process_open_and_stop(conn, dt, row)
        else:
            srow = conn.execute("SELECT cash,units,cost_basis,entry_price,stop_price FROM account WHERE id=1").fetchone()
            cash, units, cost, entry, stop = map(float, srow)

        pos = d.index.get_loc(dt)
        if pos + 1 < lookback:
            raise ValueError("Insufficient lookback rows before decision date.")
        window = d.loc[:dt, features].tail(lookback).to_numpy(dtype=float)
        if window.shape != (lookback, len(features)) or not np.isfinite(window).all():
            raise ValueError(f"Invalid feature window on {dt.date()}.")
        probs = calibrated_probabilities(models, scaler, window, meta["temperature"])
        ctx = make_context(row, probs, atr_extreme)
        signal, confidence, reason = judge_signal(ctx, cash, units)

        conn.execute(
            """INSERT OR REPLACE INTO decisions(date,signal,confidence,probabilities,reason,model_version,trained_through)
            VALUES(?,?,?,?,?,?,?)""",
            (str(dt.date()), signal, confidence, json.dumps(probs), reason,
             meta.get("model_version"), str(trained_through))
        )
        conn.execute(
            """UPDATE account SET pending_signal=?,pending_date=?,pending_probs=?,
               pending_atr_pct=?,last_decision_date=? WHERE id=1""",
            (signal, str(dt.date()), json.dumps(probs), float(row.atr_pct), str(dt.date()))
        )
        equity_value = cash + units*float(row.Close)
        conn.execute(
            "INSERT OR REPLACE INTO equity(date,close,cash,units,equity) VALUES(?,?,?,?,?)",
            (str(dt.date()), float(row.Close), cash, units, equity_value)
        )

        ledger_payload = {
            "datetime": str(dt.date()), "agent_id": "JUDGE-FULL-PAPER",
            "forecast": probs, "signal": signal, "action": "PENDING_NEXT_OPEN",
            "quantity": 0.0, "price": float(row.Close),
            "portfolio_before": equity_value, "portfolio_after": equity_value,
            "model_version": meta.get("model_version"), "trained_through": str(trained_through),
            "reason": reason, "mode": "PAPER_ONLY"
        }
        conn.commit()
        # Separate audit chains. Failure is surfaced; no existing ledger is recreated.
        fill_ledger_hashes = []
        for side, qty, px, fee_paid, fill_reason, decision_date in fills:
            fill_payload = {
                "datetime": str(dt.date()), "agent_id": "PAPER-EXECUTOR",
                "forecast": {}, "signal": "FILL", "action": side,
                "quantity": float(qty), "price": float(px),
                "portfolio_before": None, "portfolio_after": None,
                "fee": float(fee_paid), "decision_date": decision_date,
                "reason": fill_reason, "mode": "PAPER_ONLY"
            }
            fill_hash = append_paper_chain(paper_ledger_path, fill_payload) if require_paper_ledger else "SKIPPED"
            fill_ledger_hashes.append(fill_hash)
            append_project_event(
                "PAPER_FILL",
                {"date": str(dt.date()), "side": side, "quantity": float(qty),
                 "price": float(px), "fee": float(fee_paid), "decision_date": decision_date,
                 "paper_ledger_hash": fill_hash, "mode": "PAPER_ONLY"},
                project_ledger_path
            )

        paper_hash = append_paper_chain(paper_ledger_path, ledger_payload) if require_paper_ledger else "SKIPPED"
        project_result = append_project_event(
            "PAPER_DECISION",
            {"date": str(dt.date()), "signal": signal, "probabilities": probs,
             "reason": reason, "paper_ledger_hash": paper_hash, "mode": "PAPER_ONLY"},
            project_ledger_path
        )
        results.append({
            "date": str(dt.date()), "signal": signal, "confidence": confidence,
            "probabilities": probs, "reason": reason, "equity": equity_value,
            "paper_ledger_hash": paper_hash, "fill_ledger_hashes": fill_ledger_hashes,
            "project_ledger": project_result, "simulated_fills": fills
        })
        last = str(dt.date())

    conn.execute("INSERT INTO engine_runs(ran_at_utc,latest_candle,status,details) VALUES(?,?,?,?)",
                 (utc_now(), str(d.index[-1].date()), "OK", json.dumps(results, default=str)))
    conn.commit()
    conn.close()
    return {"status": "OK", "latest_candle": str(d.index[-1].date()),
            "new_decisions": len(results), "results": results}
