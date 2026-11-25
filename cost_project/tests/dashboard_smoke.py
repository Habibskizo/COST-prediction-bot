"""Dashboard check after every ledger update (run by the GitHub workflow and locally).

Loads dashboard.py headless with Streamlit's AppTest on all three evaluation windows and checks that
  * it raises no exception,
  * the review window ends at the newest forward data end (so the latest decisions are shown),
  * the ledger block count it displays equals the number of blocks in blockchain_ledger.json, and the chain is VALID.
Read-only: it writes nothing. Exit code 0 = OK, 1 = problem (the workflow run then fails and GitHub e-mails the owner).
"""
import glob
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
from streamlit.testing.v1 import AppTest  # noqa: E402

chain = json.load(open("blockchain_ledger.json", encoding="utf-8"))
ends = [json.load(open(p, encoding="utf-8"))["data_end"] for p in glob.glob("cost_project/results/forward_*_summary.json")]
want_end = min(max(ends), "2026-11-30") if ends else None    # the review window ends at the 30 Nov close

problems = []
at = AppTest.from_file("dashboard.py", default_timeout=900)
at.run()
if at.exception:
    problems.append("review window: " + at.exception[0].message[:300])
side = " ".join(m.value for m in at.sidebar.markdown)
if f"VALID · {len(chain)} blocks" not in side:
    problems.append(f"sidebar does not show 'VALID · {len(chain)} blocks'")
body = " ".join(m.value for m in at.markdown)
if want_end:
    import pandas as pd
    label = f"{pd.Timestamp(want_end):%d %b %Y}"
    if f"→ {label}" not in body:
        problems.append(f"review window does not reach the newest data end {want_end}")
for i in (1, 2):
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[i]).run()
    if at.exception:
        problems.append(f"{at.sidebar.radio[0].value}: " + at.exception[0].message[:300])

if problems:
    print("DASHBOARD CHECK FAILED:\n  " + "\n  ".join(problems))
    sys.exit(1)
print(f"DASHBOARD OK: 3 windows, 0 exceptions, ledger {len(chain)} blocks VALID, review window to {want_end}")
