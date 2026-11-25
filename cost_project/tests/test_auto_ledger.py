import copy, json, os, shutil, sys, tempfile
import pandas as pd
sys.path.insert(0, sys.argv[1]); import auto_ledger as al
REAL = os.path.join(al.ROOT, "blockchain_ledger.json"); real_sha = al.file_sha(REAL)
tmp = tempfile.mkdtemp(); al.BC = os.path.join(tmp, "bc.json"); al.LOG = os.path.join(tmp, "log.txt"); al.BACKUPS = os.path.join(tmp, "bk")
shutil.copy(os.path.join(al.ROOT, "ledger_backups", "auto", "blockchain_ledger_20261125T132107Z.json"), al.BC)  # 36-block state
s, rep, px_all, sig = al.newest_forward()
chain = json.load(open(al.BC)); assert len(chain) == 36
# 1) DECISION for 11-20 at its close (data cut to 11-20, clock before the next open)
orig = al.next_open_utc; al.next_open_utc = lambda t: pd.Timestamp("2100-01-01")
new, w = al.plan_blocks(chain, s, rep, px_all.loc[:"2026-11-20"], sig); al.next_open_utc = orig
assert [(d["datetime"], d["block_type"]) for d in new] == [("2026-11-20", "DECISION")], new
for d in new:
    b = {"index": len(chain), "data": d, "prev_hash": chain[-1]["hash"]}; b["hash"] = al.bhash(b); chain.append(b)
json.dump(chain, open(al.BC, "w"))
# 2) next run with data to 11-23: FILL linked to the DECISION; 11-23 DECISION refused (its next open has passed)
px = px_all.loc[:"2026-11-23"]
new, w = al.plan_blocks(chain, s, rep, px, sig); print([(d["datetime"], d["block_type"]) for d in new])
f = new[0]
assert f["block_type"] == "FILL" and f["decision_block_hash"] == chain[-1]["hash"]
assert f["portfolio_before"] == 1196427.69 and abs(f["portfolio_after"] - 1191825.01) < 1.5 and abs(f["price"] - 1090.140015) < 1e-3
assert len(new) == 1 and "DECISION not written" in w[0]
# 3) sync writes, stays valid, second sync adds nothing
al.newest_forward = lambda: (s, rep, px, sig)
c, n = al.sync(write=True); c2, n2 = al.sync(write=True)
assert n == 1 and n2 == 0 and al.chain_valid(c2)[0]
# 4) tamper detection
bad = copy.deepcopy(c2); bad[37]["data"]["portfolio_after"] += 1; assert not al.chain_valid(bad)[0]
# 5) a jump in the chain value is refused
c3 = json.load(open(al.BC))
try:
    al.plan_blocks(c3[:36], s, rep, px_all.loc[:"2026-11-23"] * 1.01, sig); raise AssertionError("not refused")
except SystemExit as e:
    assert "does not continue the chain" in str(e)
assert al.file_sha(REAL) == real_sha
print("ALL TESTS PASS; real ledger untouched")
