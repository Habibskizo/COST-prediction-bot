# CLAUDE.md — Project Operating Rules (generic version, from the COST project)

## Mission
Audit and improve this asset's quantitative-research notebook without contaminating out-of-sample evidence, following
`PLAYBOOK.md` phase by phase. Correctness, reproducibility and honest evaluation come before higher scores.

## How to work
1. Read `PLAYBOOK.md` first, then the notebook, data and ledgers. Start read-only; report the plan and highest-risk findings.
2. Use targeted searches; cite cell numbers and function names; do not dump whole cells or reread unchanged files.
3. Keep `AUDIT_NOTES.md` up to date: findings, decisions, pre-registrations, files changed, tests actually run.
4. Back up originals before edits (`AUDIT_BACKUP_<date>/` + SHA256SUMS); work on copies; small traceable changes.
5. Python on this PC: `C:\Users\hp\anaconda3\python.exe` (`python` is the Windows Store stub).

## Non-negotiable research rules
- No future information in features, labels, preprocessing, tuning, calibration, thresholds, feature selection or execution.
- A decision at close t may use data up to t only and fills at the next session's open.
- Purge by actual outcome date: a training label is eligible only if its full horizon ends strictly before the boundary.
- Fit scalers, thresholds and quantiles on training rows only. Validation may select settings; the test never.
- Compare all strategies on identical dates, targets, costs and execution; always include buy & hold and naive baselines.
- Pre-register (in AUDIT_NOTES.md) any new design before computing its results; never promote a rule found after seeing the test.
- Report accuracy-type metrics in %, with baselines/chance; label results **executed**, **static inspection** or **proposed**.

## Ledgers and safety
- Never create new ledger files. `project_ledger.json` = project history; `blockchain_ledger.json` = only the review-window
  decisions of the headline strategy.
- Never overwrite or delete a ledger, cell, file or model without explaining why and getting approval; archive first.
- Do not invent missing data; stop and report the exact missing item.
- Fixed seeds, explicit dependency checks, no reliance on stale kernel state.
