# Claude Code Task — Full Audit of QNT_Final_Corrected_Research

You are the senior quantitative researcher, ML auditor and Python notebook engineer for this project. Follow `CLAUDE.md` and `QNT_PROJECT_CONTEXT.md` first.

## Objective
Audit `QNT_Final_Corrected_Research(2).ipynb` as the candidate main QNT/USD research notebook. Determine whether it is safe, causally valid, reproducible and worth continuing. Then, only after reporting the read-only findings and receiving approval, create a corrected copy with verified fixes.

Do not assume the notebook is correct because it is named “Final Corrected”. Do not optimize for a high backtest return. Prevent leakage and false confidence.

## Phase 0 — project inventory (read-only)
- List project files and identify the exact notebook, QNT CSV, any BTC/ETH files, existing model bundles, ledgers, environment files and previous reports.
- Inspect notebook metadata, all 59 cells, execution counts and cached outputs.
- Record Python and relevant package versions without reinstalling anything.
- Confirm the actual CSV schema, timezone, frequency, duplicate dates, missing dates, OHLC consistency, zero/invalid prices, volume anomalies and date range.
- If the required CSV is absent, do not fabricate it or claim execution. Continue with static inspection and state what cannot be tested.

## Phase 1 — map the notebook
Create a concise cell map covering:
- data loading/cleaning;
- feature engineering (BASE_CORE, MR, TECH, AMD, ICT);
- target construction;
- train/validation/tuning;
- MLP and other models;
- walk-forward evaluation;
- agents/judge;
- portfolio simulator;
- ledger;
- classical/deep-learning baselines;
- two-year holdout;
- 60-observation evaluation;
- advanced purged walk-forward/calibration/regime layer;
- deployment bundle;
- three-observation BTC/ETH experiment.

Map variable dependencies and identify cells that rely on globals defined elsewhere. Identify cells that are empty, duplicated, obsolete, contradictory or unsafe to run out of order.

## Phase 2 — leakage and causal-timing audit (highest priority)
Trace every feature and target to its raw timestamps. Specifically inspect:
1. All `shift`, `rolling`, centered rolling windows, `ewm`, `ffill`, `bfill`, pivot/swing logic, extrema, quantiles and forward returns.
2. Whether the centered ICT swing high/low is only exposed after the `K`-bar confirmation delay.
3. Whether AMD/ICT flags, `pd_pos`, FVG and order-block features are known at the close when the model makes its decision.
4. Whether a feature at date t uses only data available at the close of t.
5. Whether the target's complete outcome horizon ends strictly before each training/validation/test boundary.
6. Whether all training labels are purged at every fold boundary, including the internal 85/15 split.
7. Whether theta, quantiles, clipping bounds, regime thresholds, feature selection, scaling and calibration are fitted on training-only information.
8. Whether validation is used for early stopping and tuning in a controlled way, and whether repeated use makes it a de facto training/tuning set.
9. Whether overlapping lookback windows create any unintended leakage beyond the intended shared historical feature context.
10. Whether the BTC/ETH close for the same date was available at the QNT decision timestamp. Do not assume daily bars close simultaneously.

For every suspected leak, provide a minimal reproducible explanation and severity. Distinguish actual leakage from a conservative design choice.

### Required boundary rule
For a decision at `t` with horizon `h`, the training observation is eligible at a boundary `B` only when its label's final outcome timestamp is strictly earlier than `B`. Implement this using explicit outcome dates, not an approximate row-count purge. For the internal validation split, apply the same rule. Make the horizon configurable and test h=1 and h=3.

## Phase 3 — investigate these known audit leads
Confirm or reject each lead against the current source:
- The legacy `walk_forward()` appears to use `(idx < fold_start) & finite(fwd)` without requiring `next_date < fold_start`.
- Its internal chronological 85/15 train/validation split appears not to purge labels that cross the validation boundary.
- Its theta estimate appears to use all `fwd` rows with `idx < start`, potentially including the return whose outcome is in the first test fold.
- `walk_forward_generic()` appears to repeat the same unpurged pattern.
- The advanced `walk_forward_advanced()` purges training labels at the outer fold boundary, but its theta and inner fit/validation boundary need review.
- The hyperparameter search selects `BEST_CFG`; a later cell overwrites `mk` with hard-coded dropout/L2/learning-rate values before “tuned” confirmation. Verify whether this is actually the selected configuration.
- The final two-year holdout, final 60-observation evaluation and walk-forward confirmation may overlap or have inconsistent roles. Map their exact date ranges and usage.
- The 60-observation evaluation calls the legacy walk-forward implementation.
- The deployment-bundle cell deletes existing `model_*.keras` files before writing replacements.
- The ledger cell saves to a fixed filename, then performs an intentional in-memory tamper test. Verify whether reruns overwrite evidence and whether saved data remains valid.
- The deployment bundle's training-through date, target threshold, scaler, calibration and model metadata must agree.
- `NN_CONFIG` is marked documentation-only. The active model is `build_model()` MLP unless proven otherwise.
- The experimental BTC/ETH track is a separate three-observation target and must not be combined with one-day results.

## Phase 4 — simulator audit
Trace `simulate()`, `run()`, `buy_hold()`, stop logic and accounting line by line.
- Decision timestamp vs fill timestamp.
- Open price, slippage and fee application on both entry and exit.
- Cash, units, average entry, cost basis, realized P&L and equity marking.
- Position sizing and whether nominal risk really matches the stated 2% rule.
- Stop trigger, gap-through-stop fill, same-session entry/stop behavior and OHLC path assumptions.
- Whether stop/exit orders can use information unavailable at decision time.
- Whether repeated signals, partial fills, trading restrictions and long-only behavior are explicit.
- Whether strategy and benchmark start/end dates and valuation points are identical.
- Whether reported Sharpe annualization is appropriate for daily crypto data.
- Whether trade count, closed trades, turnover, fees and slippage are correctly measured.

Build small deterministic unit tests for at least: no trade, buy then hold, sell, stop hit, gap-through-stop, fees/slippage, and final-day handling.

## Phase 5 — model and experiment audit
- Assess class imbalance, target threshold stability, MLP size vs sample size, seed variance, regularization, early stopping, probability calibration and confidence.
- Compare against majority, always-HOLD, yesterday direction, RSI/SMA rules, logistic regression, random forest, gradient boosting, SVM and the notebook's other models on identical dates.
- Ensure missing classes are handled safely in probability outputs.
- Evaluate feature-set comparisons without reusing the final holdout.
- Check whether model comparisons use the same target, feature availability and dates.
- Keep the three-observation BTC/ETH experiment isolated; verify fold-specific quantile labels and volatility scaling.
- Do not add complex models unless a simple baseline is demonstrably inadequate and sample size supports the added complexity.

## Phase 6 — read-only report BEFORE edits
Write `AUDIT_NOTES.md` and report:
1. Executive verdict: suitable / suitable after corrections / not suitable yet.
2. Critical, high, medium and low findings.
3. Exact notebook cell numbers and function/variable names.
4. Evidence for each finding.
5. Which tests were actually executed vs static inspection only.
6. What data/dependencies are missing.
7. Proposed minimal corrections and expected impact on comparability.
8. Which holdout(s) must remain sealed.
9. A proposed execution plan and estimated computational cost.

STOP after this report and ask for approval before editing, executing the full notebook, running expensive training, or touching any holdout.

## Phase 7 — after explicit approval only
- Copy the original to `QNT_Final_Corrected_Research_AUDITED.ipynb`; never overwrite the original.
- Fix only confirmed issues, preserving research intent.
- Centralize target horizon, class order, date boundaries, selected model config and execution costs in one explicit configuration section.
- Add robust chronological split helpers that return train/validation/test indices and outcome dates.
- Purge every split using actual label outcome timestamps.
- Make the feature pipeline reproducible and assert causal availability.
- Make execution order explicit; add precondition checks and remove hidden stale-global dependencies.
- Protect ledger and model-bundle outputs with versioned paths, backup and integrity checks.
- Do not silently delete existing model files or ledgers.
- Add tests for label timing, boundary purging, scaler fit scope, feature causality, simulation accounting and ledger integrity.
- Keep one-day and three-observation research tracks separate.
- Do not select a model using final holdout performance.

## Phase 8 — verification and final delivery
Only run what the available data/environment supports. Prefer targeted tests before a clean top-to-bottom notebook run. If a full run is infeasible, say exactly why.

Deliver:
- `QNT_Final_Corrected_Research_AUDITED.ipynb` (only if approved and created);
- `AUDIT_NOTES.md`;
- `FINAL_AUDIT_REPORT.md`;
- a concise comparison of original vs corrected methodology;
- test log with actual commands/results and environment versions;
- final holdout status: untouched / used only once after freeze / compromised.

Never claim improved accuracy, profitability or successful execution without fresh evidence. A negative result is acceptable and valuable.
