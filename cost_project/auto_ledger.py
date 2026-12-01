"""Autonomous paper-decision logger for blockchain_ledger.json.
Decision-making strategy since 2026-12-01: Track C (LSTM return forecaster + 4 agents). The former chain of the
pre-registered v2 Buy & Hold is archived in ledger_archive/v2_buyhold/ (see `migrate` and AUDIT_NOTES section 7).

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
comes from the frozen Track C refit (LSTM weights loaded from frozen/forward_refit_2026-10-01) and its fixed agent
rules; Track A / Track B probabilities are stored for information only.
HYPOTHETICAL PAPER DECISIONS - no broker, no order, not live trading.
"""
import glob
import hashlib
import json
import os
import shutil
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
# Who writes the ledger: "local" (this PC) or "cloud" (GitHub Actions). File committed in the repo.
WRITER = (open(os.path.join(HERE, "LEDGER_WRITER")).read().strip()
          if os.path.exists(os.path.join(HERE, "LEDGER_WRITER")) else "local")
IN_CLOUD = os.environ.get("GITHUB_ACTIONS") == "true"
MIRROR = WRITER == "cloud" and not IN_CLOUD          # this PC only mirrors GitHub: never writes tracked files
if MIRROR:
    LOG = os.path.join(HERE, "auto_ledger_local_log.txt")      # untracked, so `git pull` never conflicts
RECEIPTS = os.path.join(ROOT, "ledger_receipts.txt")
BACKUPS = os.path.join(ROOT, "ledger_backups", "auto")
LOCK = os.path.join(HERE, "auto_ledger.lock")

REVIEW_FROM, REVIEW_TO = "2026-10-01", "2026-11-30"
REVIEW_PHASE = "review_test_2026-10-01_2026-11-30"
FWD_PHASE = "forward_live_paper_2026-12-01_onward"
AGENT, ASSET = "COST-C-LSTM", "COST"
OLD_AGENT = "COST-V2-SELECTED"                       # archived chain (pre-registered v2 Buy & Hold)
STRATEGY = ("Track C: LSTM next-day return forecaster (32 units, lookback 20, 5-seed ensemble) + 4 agents "
            "(forecast / strategy / risk / execution), refit once on outcomes before 2026-10-01")
MODEL_VERSION = ("cost-trackC lstm-u32-lb20-tau0.0005-5seeds, refit 2026-10-01 (frozen bundle) | info only: "
                 "trackA mlp-lb20-dr0.5-l20.01-lr0.0003, trackB HGB-d2")
ARCHIVE = os.path.join(ROOT, "ledger_archive", "v2_buyhold")
SUBMITTED = os.path.join(ROOT, "blockchain_ledger_SUBMITTED_2026-10-01_2026-11-30.json")
NOTE_REVIEW = "hypothetical paper test, USD 1M cash on 2026-10-01, not live"
NOTE_FWD = ("hypothetical paper decision: forward continuation of the USD 1M Track C paper portfolio after the review "
            "window, logged automatically; not live trading, no broker order")
DISCLOSURE = ("Track C was made the decision-making strategy on 2026-12-01 by the project owner, AFTER the Oct-Nov "
              "review results were known (post-hoc choice, not pre-registered). The pre-registered v2 selection was "
              "Buy & Hold; its chain is archived unchanged in ledger_archive/v2_buyhold/. Track C itself is unchanged: "
              "frozen config (validation 2012-15) and the single 2026-10-01 refit. In the review window Track C bought "
              "at the 2 Oct open and never sold, so its USD result equals Buy & Hold's.")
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


NON_DECISION = ("REVIEW_END", "CHAIN_START")


def last_decision(chain):
    """Date of the newest decision of the current agent (REVIEW_END / CHAIN_START are not decisions)."""
    ds = [b["data"]["datetime"] for b in chain if b["data"].get("agent_id") == AGENT and btype(b) not in NON_DECISION]
    return max(ds) if ds else "0000-00-00"


def chain_start_block(old_chain, old_sha, sub_sha):
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {"datetime": REVIEW_FROM, "agent_id": AGENT, "asset": ASSET, "phase": REVIEW_PHASE, "strategy": STRATEGY,
            "block_type": "CHAIN_START", "action": "NONE",
            "replaces_chain": {"agent_id": OLD_AGENT, "archived_as": "ledger_archive/v2_buyhold/blockchain_ledger.json",
                               "blocks": len(old_chain), "tip_hash": old_chain[-1]["hash"], "file_sha256": old_sha,
                               "submitted_snapshot_sha256": sub_sha},
            "disclosure": DISCLOSURE,
            "late_logging": ("Oct-Nov Track C decisions are written on the logged_at_utc date as late entries, from the "
                             "same frozen model outputs as the locked review run (results/C_octnov_events.csv)."),
            "start_capital_usd": 1000000.0, "model_version": MODEL_VERSION, "note": NOTE_REVIEW,
            "logged_at_utc": now, "logged_by": "auto_ledger.py"}


def migrate(write=True):
    """One-off switch (2026-12-01): archive the v2 Buy & Hold chain + its submitted snapshot, start the Track C chain.
    Nothing is deleted: files are copied/moved unchanged into ledger_archive/v2_buyhold/. Returns the chain to sync."""
    chain = json.load(open(BC))
    if chain and chain[0]["data"].get("agent_id") == AGENT:
        return chain
    ok, msg = chain_valid(chain)
    if not ok:
        raise SystemExit(f"old chain invalid ({msg}) - refusing to archive it; nothing written")
    if any(b["data"].get("agent_id") != OLD_AGENT for b in chain):
        raise SystemExit("old chain holds blocks of an unexpected agent - stop, nothing written")
    old_sha = file_sha(BC)
    sub_sha = file_sha(SUBMITTED) if os.path.exists(SUBMITTED) else None
    start = {"index": 0, "data": chain_start_block(chain, old_sha, sub_sha), "prev_hash": "0" * 64}
    start["hash"] = bhash(start)
    if not write:
        log(f"dry-run: would archive the v2 chain ({len(chain)} blocks, sha {old_sha[:16]}) and start the Track C chain")
        return [start]
    os.makedirs(ARCHIVE, exist_ok=True)
    dst = os.path.join(ARCHIVE, "blockchain_ledger.json")
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists - stop, nothing overwritten")
    shutil.copyfile(BC, dst)
    if file_sha(dst) != old_sha:
        raise SystemExit("archive copy differs from the original - stop")
    with open(dst + ".sha256", "w") as f:
        f.write(f"{old_sha}  blockchain_ledger.json\n")
    for src in (SUBMITTED, SUBMITTED + ".sha256"):          # the professor's v2 snapshot: moved unchanged
        if os.path.exists(src):
            shutil.move(src, os.path.join(ARCHIVE, os.path.basename(src)))
    with open(BC + ".tmp", "w") as f:
        json.dump([start], f, indent=2, default=str)
    os.replace(BC + ".tmp", BC)
    log(f"MIGRATED: v2 Buy & Hold chain ({len(chain)} blocks, sha {old_sha[:16]}) archived to "
        f"{os.path.relpath(ARCHIVE, ROOT)}; Track C chain started (CHAIN_START {start['hash'][:16]})")
    return json.load(open(BC))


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
    evp = os.path.join(RES, f"forward_{s['data_end']}_trackC_events.csv")
    if not os.path.exists(evp):
        raise SystemExit(f"{os.path.basename(evp)} missing (forward run made before the Track C switch) - run cost_forward.py")
    ev = pd.read_csv(evp, parse_dates=["decision_date", "fill_date"])
    return s, rep, px, sig, ev


def plan_blocks(chain, s, rep, px, sig, ev):
    """Return the list of `data` dicts to append, in order. Pure function of the inputs plus the clock.
    `ev` = Track C event table from cost_forward.trackc_forward (one row per decision; the last row may be pending)."""
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if not chain or btype(chain[0]) != "CHAIN_START" or chain[0]["data"].get("agent_id") != AGENT:
        raise SystemExit("chain does not start with the Track C CHAIN_START block - run migrate first")
    sha = rep["COST"]["sha256"]
    bar = "provisional" if rep.get("provisional") else "final"
    ev = ev[ev.decision_date >= pd.Timestamp(REVIEW_FROM)].reset_index(drop=True)
    ev = ev.rename(columns={"forecast_mu_%": "mu_pct", "forecast_sd_%": "sd_pct"})

    by_date = {}
    for b in chain:
        if b["data"].get("agent_id") == AGENT and btype(b) not in NON_DECISION:
            by_date.setdefault(b["data"]["datetime"], []).append(b)

    def views(t):
        if t not in sig.index or pd.isna(sig.loc[t, "p_sell"]):
            raise SystemExit(f"no model view for {t.date()} in the forward signals - stop")
        r = sig.loc[t]
        return {"trackA_probs": {"SELL": round(float(r.p_sell), 6), "HOLD": round(float(r.p_hold), 6),
                                 "BUY": round(float(r.p_buy), 6)}, "trackB_p_up": round(float(r.p_up), 6)}

    def trackc(r):
        return {"forecast_mu_pct": round(float(r.mu_pct), 6), "forecast_sd_pct": round(float(r.sd_pct), 6),
                "seed_agree_up": round(float(r.seed_agree_up), 4), "strategy_signal": r.strategy_signal,
                "risk_target_weight": round(float(r.risk_target_weight), 6), "risk_reason": r.risk_reason}

    # The investment window is 1 Oct -> 30 Nov close. A decision made at the 30 Nov close executes at the 1 Dec open,
    # so it belongs to the forward continuation; decisions up to 27 Nov (valued up to the 30 Nov close) are the review.
    in_review = lambda dd: dd < REVIEW_TO

    def base(dd, review=None):
        rv = in_review(dd) if review is None else review
        return {"datetime": dd, "agent_id": AGENT, "asset": ASSET, "phase": REVIEW_PHASE if rv else FWD_PHASE,
                "strategy": STRATEGY}

    def tail(dd, extra, review=None):
        rv = in_review(dd) if review is None else review
        return {**extra, "model_version": MODEL_VERSION, "data_sha256": sha,
                "note": NOTE_REVIEW if rv else NOTE_FWD, "logged_at_utc": now,
                "logged_by": "auto_ledger.py", "bar_status": bar}

    def fill_fields(r):
        f = r.fill_date
        price = float(r.fill_price) if pd.notna(r.fill_price) else float(px.Open[f])
        return {"fill_date": str(f.date()), "action": r.action, "quantity": round(float(r.quantity), 6),
                "price": round(price, 6), "units_held": round(float(r.units_after), 6), "cash": round(float(r.cash_after), 2),
                "portfolio_before": round(float(r.portfolio_before), 2), "portfolio_after": round(float(r.portfolio_after), 2)}

    def review_end(t):
        """One-off result block at the 30 Nov close: the Track C portfolio marked to that close (position kept)."""
        fills = [b["data"] for b in chain if b["data"].get("agent_id") == AGENT and btype(b) in ("FILL", "DECISION+FILL")]
        fills += [x for x in out if x.get("block_type") in ("FILL", "DECISION+FILL")]
        last_fill = fills[-1] if fills else None
        if last_fill is None or last_fill.get("fill_date") != REVIEW_TO:
            raise SystemExit(f"{REVIEW_TO}: no FILL ending at the {REVIEW_TO} close - stop")
        units, cash = last_fill["units_held"], last_fill["cash"]
        final = round(cash + units * float(px.Close[t]), 2)
        if abs(last_fill["portfolio_after"] - final) > 1e-6 * final:
            raise SystemExit(f"{REVIEW_TO}: last FILL value {last_fill['portfolio_after']} != marked value {final} - stop")
        rowC = s["review_window_all_strategies"]["Track C · LSTM + 4 agents"]
        if abs(rowC["final_usd"] - final) > 1e-6 * final:
            raise SystemExit(f"{REVIEW_TO}: REVIEW_END value {final} differs from the review table {rowC['final_usd']} - stop")
        start = 1000000.0
        return {**base(REVIEW_TO, review=True), "block_type": "REVIEW_END", "action": "NONE (window closed; position kept)",
                "valuation": (f"mark-to-market at the {REVIEW_TO} close; open position NOT sold - "
                              "Track C continues in the forward phase"),
                "close": round(float(px.Close[t]), 6), "units_held": round(units, 6), "cash": round(cash, 2),
                "start_capital_usd": start, "start_date": REVIEW_FROM,
                "final_value_usd": final, "net_profit_usd": round(final - start, 2),
                "return_pct": round(100 * (final / start - 1), 4), "trades": int(rowC["trades"]),
                "costs_paid_usd": round(float(rowC["costs_usd"]), 2),
                "dividends": "included through dividend-adjusted (total-return) prices, e.g. the $30 special dividend of 2026-11-24",
                "info_exit_costs_if_sold_usd": round(units * float(px.Close[t]) * 0.0015, 2),
                **tail(REVIEW_TO, {}, review=True)}

    has_end = any(btype(b) == "REVIEW_END" for b in chain)
    prev = [b["data"] for b in chain if b["data"].get("portfolio_after") is not None]
    last_after = prev[-1]["portfolio_after"] if prev else None
    out, warnings = [], []
    for r in ev.itertuples():
        t = r.decision_date
        dd = str(t.date())
        if dd == REVIEW_TO and not has_end:
            out.append(review_end(t))
            has_end = True
        blocks = by_date.get(dd, [])
        types = {btype(b) for b in blocks}
        has_dec = bool(types & {"DECISION", "DECISION+FILL"})
        has_fill = bool(types & {"FILL", "DECISION+FILL"})
        if has_fill:
            continue
        filled = pd.notna(r.fill_date)
        # every decision must start from the value where the chain left off (rel. tol.: dividend-rescale rounding)
        exp = next((x["portfolio_after"] for x in reversed(out) if x.get("portfolio_after") is not None), last_after)
        if exp is not None and abs(exp - float(r.portfolio_before)) > 1e-6 * exp:
            raise SystemExit(f"{dd}: portfolio_before {float(r.portfolio_before):.2f} does not continue the chain ({exp}) - stop")
        if has_dec and filled:                                       # FILL for a committed decision
            dec = next(b for b in blocks if btype(b) == "DECISION")
            if dec["data"]["action"] != r.action:
                warnings.append(f"{dd}: DECISION said {dec['data']['action']}, execution did {r.action}")
            out.append({**base(dd), "block_type": "FILL", "decision_block_hash": dec["hash"], **fill_fields(r),
                        **tail(dd, {})})
        elif filled:                                                 # decision not logged at its close -> late entry
            out.append({**base(dd), "block_type": "DECISION+FILL", "late_entry": True, **fill_fields(r),
                        **tail(dd, {"track_c": trackc(r), "model_views_info_only": views(t)})})
        elif not has_dec:                                            # newest close: commit before the next open
            if pd.Timestamp.now(tz="UTC").tz_localize(None) >= next_open_utc(t):
                warnings.append(f"{dd}: the next session has already opened but its bar is not in the data yet; "
                                f"DECISION not written (it would not be a pre-open commitment) - it will be logged "
                                f"as a late DECISION+FILL once the fill bar is available")
                continue
            out.append({**base(dd), "block_type": "DECISION", "action": r.action,
                        "target_weight": round(float(r.risk_target_weight), 6),
                        "execution": "next session open (pending)", "decision_close": round(float(px.Close[t]), 6),
                        "units_held": round(float(r.units_before), 6), "cash": round(float(r.cash_before), 2),
                        "portfolio_before": round(float(r.portfolio_before), 2),
                        **tail(dd, {"track_c": trackc(r), "model_views_info_only": views(t)})})
    return out, warnings


def sync(write=True):
    s, rep, px, sig, ev = newest_forward()               # fail before migrating if the forward run lacks Track C
    chain = migrate(write=write)
    ok, msg = chain_valid(chain)
    if not ok:
        raise SystemExit(f"blockchain_ledger.json invalid before writing: {msg} - stop")
    new, warnings = plan_blocks(chain, s, rep, px, sig, ev)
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
    complete = any(btype(b) == "REVIEW_END" for b in rv)       # result at the 30 Nov close written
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
    run = lambda *a: subprocess.run([GIT, *a], cwd=ROOT, capture_output=True, text=True)
    paths += ["ledger_archive", os.path.basename(SUBMITTED), os.path.basename(SUBMITTED) + ".sha256"]
    tracked = set(run("ls-files").stdout.split("\n"))
    run("add", "-A", "--", *[p for p in paths if os.path.exists(os.path.join(ROOT, p)) or p.replace(os.sep, "/") in tracked])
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


# ---------------------------------------------------------------- health check: verify, self-repair, alert
GIT = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
GH = shutil.which("gh") or r"C:\Program Files\GitHub CLI\gh.exe"
HEALTH = os.path.join(HERE, "health_status_local.json" if MIRROR else "health_status.json")
# NYSE full-day closures (official calendar); only used to know which session should already be in the ledger
NYSE_HOLIDAYS = {"2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
                 "2026-09-07", "2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26",
                 "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"}


def last_complete_session(now=None):
    now = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    d = now.normalize() if now.hour >= 22 else now.normalize() - pd.Timedelta(days=1)
    while d.weekday() >= 5 or str(d.date()) in NYSE_HOLIDAYS:
        d -= pd.Timedelta(days=1)
    return str(d.date())


def alert(problems):
    text = "; ".join(problems)[:240]
    ps = ("[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
          "$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02);"
          "$x = $t.GetElementsByTagName('text'); $x[0].AppendChild($t.CreateTextNode('COST auto ledger: action needed')) > $null;"
          "$x[1].AppendChild($t.CreateTextNode($env:AL_MSG)) > $null;"
          "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
          "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe')"
          ".Show([Windows.UI.Notifications.ToastNotification]::new($t))")
    try:
        subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], env={**os.environ, "AL_MSG": text},
                       capture_output=True, timeout=60)
    except Exception as e:
        log(f"alert: toast failed {e}")
    try:                                                     # one GitHub issue per day (GitHub e-mails you about it)
        title = f"auto-ledger health check failed {time.strftime('%Y-%m-%d')}"
        body = ("Automatic health check of the paper-decision ledger found problems that self-repair could not fix:\n\n"
                + "\n".join(f"- {p}" for p in problems) + "\n\nSee `cost_project/auto_ledger_log.txt`. "
                "The ledger is never modified when a run stops.")
        have = subprocess.run([GH, "issue", "list", "--state", "open", "--search", title, "--json", "title"],
                              cwd=ROOT, capture_output=True, text=True, timeout=60).stdout
        if title not in have:
            subprocess.run([GH, "issue", "create", "--title", title, "--body", body], cwd=ROOT,
                           capture_output=True, text=True, timeout=60)
    except Exception as e:
        log(f"alert: GitHub issue failed {e}")


def mirror_health(notify=True):
    """This PC when the cloud writes: pull GitHub, verify the local copy, alert if the cloud is behind. Never writes the ledger."""
    git = lambda *a: subprocess.run([GIT, *a], cwd=ROOT, capture_output=True, text=True, timeout=300)
    problems = []
    r = git("pull", "--ff-only", "-q", "origin", "main")
    if r.returncode != 0:
        problems.append("git pull failed: " + r.stderr.strip()[-200:])
    chain = json.load(open(BC))
    ok, msg = chain_valid(chain)
    last = last_decision(chain)
    expected = last_complete_session()
    if not ok:
        problems.append(f"chain INVALID: {msg}")
    # the cloud writes at ~22:30 UTC (GitHub may start late): give it 6 hours before calling the ledger late
    due = last_complete_session(pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=6))
    if last < due:
        problems.append(f"cloud ledger behind: last decision {last}, expected {expected} (check GitHub Actions)")
    status = {"checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": "mirror (cloud writes)",
              "expected_session": expected, "last_decision": last, "blocks": len(chain), "chain": msg,
              "tip": chain[-1]["hash"], "problems": problems, "ok": not problems}
    with open(HEALTH, "w") as f:
        json.dump(status, f, indent=1)
    log(f"MIRROR {'OK' if not problems else 'PROBLEMS'}: pulled, {msg}, last {last}, expected {expected}"
        + (f"; problems: {problems}" if problems else ""))
    if problems and notify:
        alert(problems)
    return 0 if not problems else 3


def health(repair=True, notify=True):
    if MIRROR:
        return mirror_health(notify)
    git = lambda *a: subprocess.run([GIT, *a], cwd=ROOT, capture_output=True, text=True, timeout=300)
    expected = last_complete_session()
    problems, actions = [], []

    def state():
        ch = json.load(open(BC))
        ok, msg = chain_valid(ch)
        last = last_decision(ch)
        return ch, ok, msg, last

    chain, ok, msg, last = state()
    if ok and last < expected and repair:                    # missed night (PC off, Yahoo down...) -> run now
        actions.append(f"ledger behind ({last} < {expected}): re-ran the job")
        run_job()
        chain, ok, msg, last = state()
    if not ok:
        problems.append(f"chain INVALID: {msg}")
    if last < expected:
        problems.append(f"ledger behind: last decision {last}, expected {expected}")
    if os.path.isdir(os.path.join(ROOT, ".git")):
        if git("status", "--porcelain", "--", "blockchain_ledger.json").stdout.strip() and repair:
            actions.append("uncommitted ledger change: committed")
            git_publish(0)
        git("fetch", "-q", "origin")
        ahead = git("rev-list", "--count", "origin/main..HEAD").stdout.strip()
        if ahead not in ("", "0") and repair:
            r = git("push", "-q")
            actions.append(f"{ahead} unpushed commit(s): push {'ok' if r.returncode == 0 else 'FAILED'}")
            ahead = git("rev-list", "--count", "origin/main..HEAD").stdout.strip()
        if ahead not in ("", "0"):
            problems.append(f"{ahead} commit(s) not on GitHub")
        remote = subprocess.run([GIT, "show", "origin/main:blockchain_ledger.json"], cwd=ROOT, capture_output=True).stdout
        if not remote or hashlib.sha256(remote).hexdigest() != file_sha(BC):      # bytes: .gitattributes is * -text
            problems.append("GitHub copy of blockchain_ledger.json differs from the local file")
    else:
        problems.append("no git repository")
    status = {"checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "expected_session": expected,
              "last_decision": last, "blocks": len(chain), "chain": msg, "tip": chain[-1]["hash"],
              "actions": actions, "problems": problems, "ok": not problems}
    with open(HEALTH, "w") as f:
        json.dump(status, f, indent=1)
    log(f"HEALTH {'OK' if not problems else 'PROBLEMS'}: {msg}, last {last}, expected {expected}"
        + (f"; actions: {actions}" if actions else "") + (f"; problems: {problems}" if problems else ""))
    if problems and notify:
        alert(problems)
    return 0 if not problems else 3


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dry-run"
    if cmd == "run":
        sys.exit(mirror_health() if MIRROR else run_job())   # mirror PC: the 23:30 task only pulls
    elif cmd == "health":
        sys.exit(health())
    elif cmd == "test-alert":
        alert(["test alert from auto_ledger.py - nothing is wrong"])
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
