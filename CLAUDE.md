# CLAUDE.md — Project Operating Rules

## Mission
Audit and improve the QNT/USD quantitative-research notebook without contaminating out-of-sample evidence. Be conservative: correctness, reproducibility and honest evaluation come before higher scores.

## How to work efficiently
1. Read `QNT_PROJECT_CONTEXT.md` and the audit request supplied by the user before touching code.
2. Inspect the repository tree and identify the exact notebook, data files, environment files and existing outputs.
3. Start with a read-only audit. Do not execute the notebook or modify files until you have reported the plan and the highest-risk findings.
4. Avoid dumping entire notebook cells or large outputs into the conversation. Use targeted searches, concise summaries, and cite cell numbers / function names. Do not repeatedly reread unchanged files.
5. Keep a short working note in `AUDIT_NOTES.md` with findings, decisions, files changed and tests actually run. Update it as work proceeds.
6. Preserve the original notebook. Make a timestamped or clearly named backup before edits; work on a copy.
7. Make small, traceable changes. Do not rewrite the whole project merely for style.

## Non-negotiable research rules
- Never use future information in features, labels, preprocessing, tuning, calibration, regime thresholds, feature selection or execution.
- For a decision at date `t`, features may use data available at the close of `t`; a next-session execution must use a realistic next-session price.
- A training label is eligible at a fold boundary only if its complete outcome horizon ends strictly before the validation/test start. Implement explicit purging using the actual next-label date (and the full horizon for multi-day targets).
- Fit scalers and all learned transforms on the training partition only. Fit thresholds/quantiles on training rows only. Validation may select settings; the final holdout may not.
- Keep one-day classification/portfolio results separate from the experimental three-observation target results.
- Compare models on identical dates, target definitions, costs and execution assumptions. Include simple baselines.
- Do not optimize thresholds, features, model choice, agents, stops or costs on final-holdout performance.
- Report class balance, accuracy, balanced accuracy, macro-F1, per-class precision/recall, confusion matrix, probability/log-loss metrics where appropriate, signal count, directional accuracy, turnover, fees, slippage, return, drawdown and benchmark comparison.
- Never describe hypothetical backtests as live performance or imply profitability is established.
- Clearly label results as **executed**, **static inspection**, or **proposed**. Never claim a test ran unless it did.

## Code and notebook safety
- Do not delete cells, outputs, files, ledgers or model bundles without explaining why and obtaining approval.
- Do not overwrite a ledger or deployment bundle silently. Add safe versioning/resume behavior and verify integrity.
- Do not silently change data source, date range, target horizon, feature definitions, model architecture or portfolio assumptions.
- Do not invent missing data or defaults. If a required CSV or dependency is missing, stop and report the exact missing item.
- Keep notebook execution reproducible: fixed seeds, explicit dependency checks, clear cell order, no hidden reliance on stale kernel variables.
- `NN_CONFIG` is documented as inactive in the current notebook. Do not claim its Conv1D/GRU/attention/multitask settings are active unless you wire them in and test them.

## Deliverables
- Preserve the original notebook.
- Produce a corrected notebook copy only after the audit plan is approved.
- Produce `AUDIT_NOTES.md` and a concise final report listing critical/high/medium findings, exact cell references, changes, tests run, unresolved risks and whether the holdout remained untouched.
- Separate proposed experiments from verified improvements. No performance claims without fresh reproducible execution.
