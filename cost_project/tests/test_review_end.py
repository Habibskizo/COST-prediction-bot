"""End of the investment window (REVIEW_END), tested on real data by pretending the window ends on 2026-11-23.
Works on a temporary copy of the 36-block ledger; the real blockchain_ledger.json is checked to be untouched.
    python tests/test_review_end.py <cost_project dir>
"""
import json, os, shutil, sys, tempfile
import pandas as pd
sys.path.insert(0, sys.argv[1]); import auto_ledger as al
REAL = os.path.join(al.ROOT, "blockchain_ledger.json"); real_sha = al.file_sha(REAL)
tmp = tempfile.mkdtemp(); al.BC = os.path.join(tmp, "bc.json"); al.LOG = os.path.join(tmp, "log.txt"); al.BACKUPS = os.path.join(tmp, "bk")
al.ROOT_SAVE, al.ROOT = al.ROOT, tmp                              # snapshot files go to the temp dir
shutil.copy(os.path.join(al.ROOT_SAVE, "ledger_backups", "auto", "blockchain_ledger_20261125T132107Z.json"), al.BC)
s, rep, px_all, sig = al.newest_forward()
px = px_all.loc[:"2026-11-24"]
al.newest_forward = lambda: (s, rep, px, sig)
al.REVIEW_TO = "2026-11-23"                                       # pretend the window closes at the 23 Nov close

new, w = al.plan_blocks(json.load(open(al.BC)), s, rep, px, sig)
got = [(d["datetime"], d["block_type"], d["phase"][:6]) for d in new]
print(got)
assert got[:3] == [("2026-11-20", "DECISION+FILL", "review"), ("2026-11-23", "REVIEW_END", "review"),
                   ("2026-11-23", "DECISION+FILL", "forwar")], got
end = new[1]
assert end["final_value_usd"] == new[0]["portfolio_after"] == round(end["units_held"] * float(px.Close["2026-11-23"]), 2)
assert abs(end["return_pct"] - 100 * (end["final_value_usd"] / 1e6 - 1)) < 1e-3 and end["cash"] == 0.0
assert "NOT sold" in end["valuation"] and 1490 < end["costs_paid_usd"] < 1510
# write it, then: snapshot is complete, review blocks are a prefix ending with REVIEW_END, a second sync adds nothing
c, n = al.sync(write=True); c2, n2 = al.sync(write=True)
assert n == len(new) and n2 == 0 and al.chain_valid(c2)[0]
path = al.snapshot(auto=True)
snap = json.load(open(path))
assert al.chain_valid(snap)[0] and snap[-1]["data"]["block_type"] == "REVIEW_END" and snap == c2[:len(snap)]
assert al.snapshot(auto=True) is None                             # written once only
assert al.last_decision(c2) >= "2026-11-23"
assert al.file_sha(REAL) == real_sha
print("REVIEW_END TESTS PASS; final value", end["final_value_usd"], "return", end["return_pct"], "%; real ledger untouched")
