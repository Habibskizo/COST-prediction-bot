"""Autonomous paper-decision logger for blockchain_ledger.json (headline strategy: v2 pre-registered Buy & Hold).

    python auto_ledger.py run        # scheduled job: fetch + recompute (cost_forward.main), then sync, receipt, git push
    python auto_ledger.py sync       # sync from the newest existing forward run, no download
    python auto_ledger.py dry-run    # show the blocks that sync would write; writes nothing
    python auto_ledger.py verify     # verify the hash chain
    python auto_ledger.py snapshot   # write a frozen copy of the Oct-Nov review blocks (the file for the professor)

Block types (commit + fill):
  DECISION        written at the close of day t, BEFORE the next open: action, target weight, close, model views.
  FILL            written after the next session: fill price (next open), portfolio after (next close),
                  plus `decision_block_hash` = hash of the DECISION block it executes.
  DECISION+FILL   the 36 original blocks, and any decision logged late (PC off, backfill): `late_entry: true`.

Safety: the chain is verified before and after writing; existing blocks are never modified; a timestamped backup
is written before each change; the write is atomic. Nothing here trains, tunes or chooses a parameter: the decision
is the frozen v2 selection (target weight 1.0), Track A / Track B probabilities are stored for information only.
HYPOTHETICAL PAPER DECISIONS - no broker, no order, not live trading.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BC = os.path.join(ROOT, "blockchain_ledger.json")
RES = os.path.join(HERE, "results")
LOG = os.path.join(HERE, "auto_ledger_log.txt")
RECEIPTS = os.path.join(ROOT, "ledger_receipts.txt")
BACKUPS = os.path.join(ROOT, "ledger_backups", "auto")
LOCK = os.path.join(HERE, "auto_ledger.lock")

REVIEW_FROM, REVIEW_TO = "2026-10-01", "2026-11-30"
REVIEW_PHASE = "review_test_2026-10-01_2026-11-30"
FWD_PHASE = "forward_live_paper_2026-12-01_onward"
AGENT, ASSET = "COST-V2-SELECTED", "COST"
STRATEGY = "v2 pre-registered selection: Buy&Hold (target weight 1.0)"
NOTE_REVIEW = "hypothetical paper test, USD 1M cash on 2026-10-01, not live"
NOTE_FWD = ("hypothetical paper decision: forward continuation of the USD 1M paper test after the review window, "
            "logged automatically; not live trading, no broker order")
FIELDS = ("index", "data", "prev_hash")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def bhash(b):
    return hashlib.sha256(json.dumps({k: b[k] for k in FIELDS}, sort_keys=True, default=str).encode()).hexdigest()


def chain_valid(ch):
    for i, b in enumerate(ch):
        if b["index"] != i:
            return False, f"block {i} has index {b['index']}"
        if b["hash"] != bhash(b):
            return False, f"block {i} content modified"
        if b["prev_hash"] != (ch[i - 1]["hash"] if i else "0" * 64):
            return False, f"block {i} link broken"
    return True, f"chain valid ({len(ch)} blocks)"


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def next_open_utc(t):
    """Earliest possible next US open after session t: next weekday 14:30 UTC (13:30 UTC in US summer time).
    Holidays only make the real open later, so this is conservative."""
    n = t + pd.Timedelta(days=1)
    while n.weekday() >= 5:
        n += pd.Timedelta(days=1)
    summer = 3 <= n.month <= 10                  # approximate US DST; earlier hour = stricter
    return n.normalize() + pd.Timedelta(hours=13 if summer else 14, minutes=30)


def btype(b):
    return b["data"].get("block_type", "DECISION+FILL")


def newest_forward():
    best = None
    for p in glob.glob(os.path.join(RES, "forward_*_summary.json")):
        s = json.load(open(p))
        if best is None or s["data_end"] > best[0]["data_end"]:
            best = (s, p)
    if best is None:
        raise SystemExit("no forward run found - run cost_forward.py first")
    s, p = best
    ddir = os.path.normpath(os.path.join(HERE, s["data_dir"]))
    rep = json.load(open(os.path.join(ddir, "data_report.json")))
    px_path = os.path.join(ddir, "COST_1D.csv")
    if file_sha(px_path) != rep["COST"]["sha256"]:
        raise SystemExit(f"{px_path}: sha256 differs from its data_report.json - stop, nothing written")
    px = pd.read_csv(px_path, index_col=0, parse_dates=True)
    sig = pd.read_csv(os.path.join(RES, f"forward_{s['data_end']}_signals.csv"), index_col=0, parse_dates=True)
    if str(px.index[-1].date()) != s["data_end"]:
        raise SystemExit("forward summary and price file disagree on the last session - stop")
    return s, rep, px, sig


def plan_blocks(chain, s, rep, px, sig):
    """Return the list of `data` dicts to append, in order. Pure function of the inputs plus the clock."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    v2 = pd.read_csv(os.path.join(RES, "octnov_v2_daily_log.csv"), parse_dates=["decision_date", "fill_date"])
    U = float(v2.units.iloc[0])
    if abs(chain[-1]["data"]["units_held"] - round(U, 6)) > 1e-6:
        raise SystemExit("last block's units_held differs from the v2 log - stop")
    model_version = chain[-1]["data"]["model_version"]
    sha = rep["COST"]["sha256"]
    bar = "provisional" if rep.get("provisional") else "final"

    by_date = {}
    for b in chain:
        if b["data"].get("agent_id") == AGENT:
            by_date.setdefault(b["data"]["datetime"], []).append(b)

    def views(t):
        if t not in sig.index or pd.isna(sig.loc[t, "p_sell"]):
            raise SystemExit(f"no model view for {t.date()} in the forward signals - stop")
        r = sig.loc[t]
        return {"trackA_probs": {"SELL": round(float(r.p_sell), 6), "HOLD": round(float(r.p_hold), 6),
                                 "BUY": round(float(r.p_buy), 6)}, "trackB_p_up": round(float(r.p_up), 6)}

    def base(dd):
        rv = dd <= REVIEW_TO
        return {"datetime": dd, "agent_id": AGENT, "asset": ASSET, "phase": REVIEW_PHASE if rv else FWD_PHASE,
                "strategy": STRATEGY}

    def tail(dd, extra):
        return {**extra, "model_version": model_version, "data_sha256": sha,
                "note": NOTE_REVIEW if dd <= REVIEW_TO else NOTE_FWD, "logged_at_utc": now,
                "logged_by": "auto_ledger.py", "bar_status": bar}

    dates = [t for t in px.index if t >= pd.Timestamp(REVIEW_FROM)]
    out, warnings = [], []
    prev_after = chain[-1]["data"].get("portfolio_after")
    for i, t in enumerate(dates):
        dd = str(t.date())
        blocks = by_date.get(dd, [])
        types = {btype(b) for b in blocks}
        has_dec = bool(types & {"DECISION", "DECISION+FILL"})
        has_fill = bool(types & {"FILL", "DECISION+FILL"})
        if has_fill:
            continue
        fill_known = i + 1 < len(dates)
        before = round(U * float(px.Close[t]), 2)
        if has_dec and fill_known:                                   # FILL for a committed decision
            dec = next(b for b in blocks if btype(b) == "DECISION")
            if abs(dec["data"]["portfolio_before"] - before) > 1e-6 * before:
                warnings.append(f"{dd}: close revised after the DECISION block "
                                f"({dec['data']['portfolio_before']} -> {before}); FILL uses current data")
            f = dates[i + 1]
            out.append({**base(dd), "block_type": "FILL", "decision_block_hash": dec["hash"],
                        "fill_date": str(f.date()), "action": dec["data"]["action"], "quantity": 0.0,
                        "price": round(float(px.Open[f]), 6), "units_held": round(U, 6), "cash": 0.0,
                        "portfolio_before": before, "portfolio_after": round(U * float(px.Close[f]), 2),
                        **tail(dd, {"model_views_info_only": dec["data"]["model_views_info_only"]})})
        elif not has_dec and fill_known:                              # decision missed at its close -> late entry
            f = dates[i + 1]
            if out == [] and prev_after is not None and abs(prev_after - before) > 1e-6 * before:   # rel. tol.: dividend rescale rounding
                raise SystemExit(f"{dd}: portfolio_before {before} does not continue the chain ({prev_after}) - stop")
            out.append({**base(dd), "block_type": "DECISION+FILL", "late_entry": True,
                        "fill_date": str(f.date()), "action": "HOLD", "quantity": 0.0,
                        "price": round(float(px.Open[f]), 6), "units_held": round(U, 6), "cash": 0.0,
                        "portfolio_before": before, "portfolio_after": round(U * float(px.Close[f]), 2),
                        **tail(dd, {"model_views_info_only": views(t)})})
        elif not has_dec:                                             # today's close: commit before the next open
            if pd.Timestamp.now(tz="UTC").tz_localize(None) >= next_open_utc(t):
                warnings.append(f"{dd}: the next session has already opened but its bar is not in the data yet; "
                                f"DECISION not written (it would not be a pre-open commitment) - it will be logged "
                                f"as a late DECISION+FILL once the fill bar is available")
                continue
            out.append({**base(dd), "block_type": "DECISION", "action": "HOLD", "target_weight": 1.0,
                        "execution": "next session open (pending)", "decision_close": round(float(px.Close[t]), 6),
                        "quantity": 0.0, "units_held": round(U, 6), "cash": 0.0, "portfolio_before": before,
                        **tail(dd, {"model_views_info_only": views(t)})})
    return out, warnings


def sync(write=True):
    chain = json.load(open(BC))
    ok, msg = chain_valid(chain)
    if not ok:
        raise SystemExit(f"blockchain_ledger.json invalid before writing: {msg} - stop")
    s, rep, px, sig = newest_forward()
    new, warnings = plan_blocks(chain, s, rep, px, sig)
    for w in warnings:
        log("WARNING " + w)
    log(f"forward data end {s['data_end']} ({'provisional' if rep.get('provisional') else 'final'} bar); "
        f"{len(chain)} blocks; {len(new)} to add: " + ", ".join(f"{d['datetime']} {d['block_type']}" for d in new))
    if not write or not new:
        if not write:
            print(json.dumps(new, indent=1))
        return chain, 0
    os.makedirs(BACKUPS, exist_ok=True)
    bk = os.path.join(BACKUPS, f"blockchain_ledger_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    with open(BC, "rb") as src, open(bk, "wb") as dst:
        dst.write(src.read())
    for d in new:
        b = {"index": len(chain), "data": d, "prev_hash": chain[-1]["hash"]}
        b["hash"] = bhash(b)
        chain.append(b)
    with open(BC + ".tmp", "w") as f:
        json.dump(chain, f, indent=2, default=str)
    os.replace(BC + ".tmp", BC)
    chain = json.load(open(BC))
    ok, msg = chain_valid(chain)
    if not ok:
        raise SystemExit(f"chain invalid AFTER writing ({msg}); restore {bk}")
    log(f"written: {msg}; tip {chain[-1]['hash'][:16]}; backup {os.path.relpath(bk, ROOT)}")
    return chain, len(new)


def snapshot(auto=False):
    chain = json.load(open(BC))
    ok, msg = chain_valid(chain)
    if not ok:
        raise SystemExit(f"chain invalid: {msg}")
    rv = [b for b in chain if b["data"].get("phase") == REVIEW_PHASE]
    if chain[:len(rv)] != rv:
        raise SystemExit("review blocks are not a prefix of the chain - stop")
    complete = any(b["data"]["datetime"] == REVIEW_TO and btype(b) in ("FILL", "DECISION+FILL") for b in rv)
    final = os.path.join(ROOT, "blockchain_ledger_SUBMITTED_2026-10-01_2026-11-30.json")
    if auto:
        if not complete or os.path.exists(final):
            return None
        path = final
    else:
        path = os.path.join(ROOT, f"blockchain_ledger_OctNov_snapshot_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    with open(path, "w") as f:
        json.dump(rv, f, indent=2, default=str)
    ok, msg = chain_valid(json.load(open(path)))
    with open(path + ".sha256", "w") as f:
        f.write(f"{file_sha(path)}  {os.path.basename(path)}\n")
    log(f"snapshot {os.path.basename(path)}: {msg}, last review decision {rv[-1]['data']['datetime']} "
        f"({btype(rv[-1])}), review window complete: {complete}")
    return path


def receipt(chain):
    line = (f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}  blocks={len(chain)}  "
            f"last={chain[-1]['data']['datetime']} {btype(chain[-1])}  tip={chain[-1]['hash']}  file_sha256={file_sha(BC)}\n")
    with open(RECEIPTS, "a") as f:
        f.write(line)


def git_publish(added):
    if not os.path.isdir(os.path.join(ROOT, ".git")):
        log("git: no repository yet - skipped")
        return
    paths = ["blockchain_ledger.json", "ledger_receipts.txt", "ledger_backups", "cost_project/auto_ledger_log.txt",
             "cost_project/results", "cost_project/data/forward"] + glob.glob(os.path.join(ROOT, "blockchain_ledger_*.json*"))
    paths = [os.path.relpath(p, ROOT) if os.path.isabs(p) else p for p in paths]
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    run("add", "--", *[p for p in paths if os.path.exists(os.path.join(ROOT, p))])
    if run("diff", "--cached", "--quiet").returncode == 0:
        log("git: nothing to commit")
        return
    tip = json.load(open(BC))[-1]
    r = run("commit", "-m", f"auto-ledger: {tip['data']['datetime']} {btype(tip)} (+{added} blocks), tip {tip['hash'][:16]}")
    log("git commit: " + (r.stdout.strip().splitlines() or [r.stderr.strip()])[0])
    if run("remote").stdout.strip():
        r = run("push")
        log("git push: " + ("ok" if r.returncode == 0 else "FAILED " + r.stderr.strip()[-300:]))


def run_job():
    if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 3 * 3600:
        log("another run is in progress (lock file) - exit")
        return 0
    open(LOCK, "w").write(str(os.getpid()))
    try:
        log("=== scheduled run start ===")
        sys.path.insert(0, HERE)
        try:
            import cost_forward
            cost_forward.main()
        except SystemExit as e:                 # e.g. no new session (holiday) or a failed integrity check
            log(f"cost_forward stopped: {e}")
        chain, added = sync(write=True)
        snapshot(auto=True)
        receipt(chain)
        git_publish(added)
        log("=== run end ===")
        return 0
    except SystemExit as e:
        log(f"STOPPED, ledger unchanged: {e}")
        return 1
    except Exception:
        log("ERROR, ledger unchanged:\n" + traceback.format_exc())
        return 2
    finally:
        os.remove(LOCK)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dry-run"
    if cmd == "run":
        sys.exit(run_job())
    elif cmd == "sync":
        chain, added = sync(write=True); snapshot(auto=True); receipt(chain)
    elif cmd == "dry-run":
        sync(write=False)
    elif cmd == "verify":
        print(chain_valid(json.load(open(BC)))[1])
    elif cmd == "snapshot":
        print(snapshot(auto=False))
    else:
        raise SystemExit(__doc__)
