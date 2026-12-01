"""Tests of the Track C ledger (auto_ledger.py after the 2026-12-01 switch). Everything runs on temporary copies;
the real blockchain_ledger.json, the archive and the submitted snapshot are checked to be untouched.

    python tests/test_trackc_ledger.py <cost_project dir>

Needs a forward run with results/forward_<end>_trackC_events.csv (written by cost_forward.py since the switch).
"""
import copy, json, os, shutil, sys, tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1]); import auto_ledger as al
REAL = al.BC; real_sha = al.file_sha(REAL)
real_chain = json.load(open(REAL))
tmp = tempfile.mkdtemp()
al.BC = os.path.join(tmp, "bc.json"); al.LOG = os.path.join(tmp, "log.txt"); al.BACKUPS = os.path.join(tmp, "bk")
al.ARCHIVE = os.path.join(tmp, "archive"); al.SUBMITTED = os.path.join(tmp, "submitted.json")
s, rep, px_all, sig, ev_all = al.newest_forward()
before_open = lambda f: (lambda *a, **k: f(*a, **k))


def with_clock_before_open(fn, *a):
    orig = al.next_open_utc; al.next_open_utc = lambda t: pd.Timestamp("2100-01-01")
    try:
        return fn(*a)
    finally:
        al.next_open_utc = orig


def cut(day):
    """Event table as a forward run with data to `day` would produce: decisions before `day` filled, `day` pending."""
    e = ev_all[ev_all.decision_date <= pd.Timestamp(day)].copy().reset_index(drop=True)
    i = e.index[-1]
    for c in ("fill_date", "quantity", "fill_price", "units_after", "cash_after", "portfolio_after"):
        e.loc[i, c] = pd.NaT if c == "fill_date" else np.nan
    return e, px_all.loc[:day]


# 1) migration of a v2 chain: archived byte-identical, new chain = CHAIN_START only
v2 = os.path.join(al.ROOT, "ledger_archive", "v2_buyhold", "blockchain_ledger.json")
src = v2 if os.path.exists(v2) else REAL                       # after the real switch the v2 chain lives in the archive
shutil.copy(src, al.BC); v2_sha = al.file_sha(al.BC)
json.dump({"x": 1}, open(al.SUBMITTED, "w"))
c = al.migrate(write=True)
assert len(c) == 1 and c[0]["data"]["block_type"] == "CHAIN_START" and al.chain_valid(c)[0]
assert al.file_sha(os.path.join(al.ARCHIVE, "blockchain_ledger.json")) == v2_sha
assert os.path.exists(os.path.join(al.ARCHIVE, "submitted.json")) and not os.path.exists(al.SUBMITTED)
assert c[0]["data"]["replaces_chain"]["file_sha256"] == v2_sha and "post-hoc" in c[0]["data"]["disclosure"]
assert al.migrate(write=True) == c                               # idempotent: a Track C chain is never migrated again
start = copy.deepcopy(c)
print("1 migration OK")


def append(chain, new):
    for d in new:
        b = {"index": len(chain), "data": d, "prev_hash": chain[-1]["hash"]}; b["hash"] = al.bhash(b); chain.append(b)
    return chain


# 2) data to 11-20, clock before the next open: late entries 10-01..11-19, then an on-time DECISION for 11-20
e, px = cut("2026-11-20")
new, w = with_clock_before_open(al.plan_blocks, start, s, rep, px, sig, e)
kinds = [(d["datetime"], d["block_type"]) for d in new]
assert kinds[-1] == ("2026-11-20", "DECISION") and all(k == "DECISION+FILL" for _, k in kinds[:-1]), kinds
assert new[0]["action"] == "BUY" and new[0]["portfolio_before"] == 1e6 and all(d.get("late_entry") for d in new[:-1])
assert new[-1]["phase"].startswith("review_test") and "track_c" in new[-1]
chain = append(copy.deepcopy(start), new)
print("2 late entries + on-time DECISION OK:", len(new), "blocks")

# 3) data to 11-23 (real clock: the 11-24 open has passed): FILL linked to the 11-20 DECISION; 11-23 DECISION refused
e, px = cut("2026-11-23")
new, w = al.plan_blocks(chain, s, rep, px, sig, e)
assert [d["block_type"] for d in new] == ["FILL"] and new[0]["decision_block_hash"] == chain[-1]["hash"], new
assert abs(new[0]["portfolio_before"] - 1196427.69) < 0.02 and abs(new[0]["portfolio_after"] - 1191825.01) < 1.5
assert any("DECISION not written" in x for x in w)
chain = append(chain, new)
print("3 FILL linkage + stale-decision refusal OK")

# 4) full data to 11-30: remaining late entries, REVIEW_END at the 30 Nov close, then the forward DECISION of 11-30
e, px = ev_all.copy(), px_all
new, w = with_clock_before_open(al.plan_blocks, chain, s, rep, px, sig, e)
kinds = [(d["datetime"], d["block_type"]) for d in new]
i_end = [k for _, k in kinds].index("REVIEW_END")
end = new[i_end]
assert end["final_value_usd"] == round(s["review_window_all_strategies"]["Track C · LSTM + 4 agents"]["final_usd"], 2)
assert kinds[-1] == ("2026-11-30", "DECISION") and new[-1]["phase"].startswith("forward"), kinds[-3:]
chain = append(chain, new)
assert al.chain_valid(chain)[0]
print("4 REVIEW_END", end["final_value_usd"], "+ forward DECISION OK")

# 5) sync through the real entry point is idempotent
json.dump(start, open(al.BC, "w"))
al.newest_forward = lambda: (s, rep, px_all, sig, ev_all)
c1, n1 = al.sync(write=True); c2, n2 = al.sync(write=True)
assert n1 > 0 and n2 == 0 and al.chain_valid(c2)[0]
print("5 sync idempotent OK:", n1, "then", n2)

# 6) tamper detection
bad = copy.deepcopy(c2); bad[5]["data"]["portfolio_after"] += 1; assert not al.chain_valid(bad)[0]
print("6 tamper detection OK")

# 7) a jump in the chain value is refused
e = ev_all.copy(); e.loc[e.index[3], "portfolio_before"] *= 1.01
try:
    al.plan_blocks(copy.deepcopy(start), s, rep, px_all, sig, e); raise AssertionError("not refused")
except SystemExit as ex:
    assert "does not continue the chain" in str(ex)
print("7 value-jump refusal OK")

# 8) a chain that does not start with CHAIN_START is refused
try:
    al.plan_blocks(real_chain if real_chain[0]["data"].get("agent_id") != al.AGENT else c2[1:], s, rep, px_all, sig, ev_all)
    raise AssertionError("not refused")
except SystemExit as ex:
    assert "CHAIN_START" in str(ex)
print("8 wrong-chain refusal OK")

assert al.file_sha(REAL) == real_sha
print("ALL TRACK C LEDGER TESTS PASS; real ledger untouched")
