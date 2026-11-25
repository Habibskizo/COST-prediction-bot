# QNT/USD Research Project — Working Context

## 1. Project objective
We are developing a disciplined quantitative research and paper-trading system for **Quant (QNT) quoted in USD**. The current candidate notebook is:

`QNT_Final_Corrected_Research(2).ipynb`

This notebook is the candidate we want to audit and potentially use as the main research notebook. It must not be assumed correct merely because its filename says “Final Corrected”.

The goal is not to force a profitable strategy. The goal is to determine whether the data, labels, features, validation, models and execution simulator are causally correct, reproducible and genuinely useful out of sample.

## 2. Notebook structure observed in the supplied file
The supplied notebook contains 59 cells (mostly code), with these major tracks:

1. Load and inspect daily QNT OHLCV data from `QNT_USD_1D_clean_New.csv`.
2. Build technical, mean-reversion, AMD-style and ICT-style features.
3. Create one-observation forward-return SELL/HOLD/BUY labels.
4. Train and tune a regularized MLP classifier.
5. Compare feature sets and run walk-forward confirmation.
6. Combine model probabilities with rule-based AMD/ICT/mean-reversion agents and a judge.
7. Simulate hypothetical trading with fees, slippage, ATR-based position sizing and stops.
8. Create a hash-linked paper-trading ledger.
9. Compare classical ML and deep-learning models.
10. Run a separate final two-calendar-year holdout.
11. Run a separate final 60-observation evaluation.
12. Add an advanced purged walk-forward/calibration/regime layer.
13. Create a paper-trading deployment bundle.
14. Run a separate experimental three-observation, volatility-scaled target with BTC/ETH features.

These are distinct research tracks. Do not merge their scores or portfolio returns into one headline result.

## 3. Current data assumptions visible in the notebook
- Expected input file: `QNT_USD_1D_clean_New.csv`.
- Expected columns: `Date`, `Open`, `High`, `Low`, `Close`, `Volume` (the notebook also removes `Adj Close` if present).
- Data is daily and indexed chronologically by `Date`.
- The prior project work observed QNT data through 2026-11-19, but Claude must verify the actual CSV in the project folder and use its real date range. Do not assume that the same file or date range is present.
- The notebook has a `%pip install tensorflow` cell. Do not blindly reinstall packages or change the environment; inspect installed dependencies first.
- The notebook's final markdown says the revised notebook was not executed because the QNT CSV was not supplied alongside that earlier copy. Treat cached notebook outputs as historical artifacts, not proof that current code works.

## 4. One-day target and model
The legacy target is based on the next-observation close-to-close return:

`fwd_ret[t] = Close[t+1] / Close[t] - 1`

The class convention is:
- `0 = SELL`
- `1 = HOLD`
- `2 = BUY`

A symmetric threshold is based on a multiplier times the standard deviation of historical forward returns. The threshold must be estimated only from eligible training labels, with each label's outcome fully known before the relevant boundary.

The active neural model in the inspected notebook is a regularized feed-forward MLP (`build_model`). The `NN_CONFIG` dictionary is explicitly marked documentation-only and is not wired into `build_model`. Do not describe Conv1D+GRU, attention, auxiliary regression or noise augmentation as active architecture.

## 5. Feature groups
The notebook defines:
- `BASE_CORE`: basic returns, ATR%, RSI, SMA ratio and volume change.
- `MR`: QNT's own log-price deviation from trailing means; this is a single-asset adaptation, not a true pair-trading ratio.
- `TECH`: realized volatility, volume, MACD, Bollinger-style deviation, candle range/location and momentum.
- `AMD`: rolling range, compression, sweep and distribution-style flags.
- `ICT`: confirmed swing/BOS/MSS, liquidity, FVG, order-block-style and premium/discount features.

The centered rolling swing-high/low calculation must be audited carefully. It appears to delay recognition by shifting the pivot confirmation by `K`, but prove that no pivot is available before its confirmation date. Also inspect all rolling windows, shifts, `ffill`, and feature availability timing.

## 6. Portfolio simulator assumptions visible in the notebook
The notebook uses:
- Initial hypothetical capital: USD 1,000,000.
- Fee: 0.1% per side in the main simulator.
- Slippage: 0.05% per side.
- Signal is generated at the close of day `t`; fill is intended at the open of `t+1`.
- ATR-based stop distance: `2 × ATR%`, clipped to 3%–20%.
- Risk sizing target: 2% of cash, with a maximum 50% cash allocation.
- A protective stop is checked against the following session's low.

Audit actual implementation carefully. Verify stop gaps, fees, cash/unit accounting, equity valuation timing, benchmark alignment, short-selling assumptions (the current logic appears long/cash only), and whether the backtest uses only predictions that would have been available at the time.

## 7. Specific high-priority issues to investigate from static inspection
These are audit leads, not final verdicts. Confirm each against the full notebook and correct only after tracing dependencies.

### Critical: ordinary walk-forward boundary purging
The legacy `walk_forward()` function in the early model cell selects training rows with `idx < fold_start` and finite `fwd_ret`, but does not require the next-observation date to be strictly before `fold_start`. A final training label may therefore consume the first test-period close. Its 85/15 internal train/validation split also needs a one-observation purge at the split boundary.

The threshold is currently estimated using `fwd[idx < start]`; the last pre-start decision can have an outcome inside the test period. Threshold estimation must use only labels whose outcome dates are strictly before the boundary.

The generic classical-ML walk-forward function appears to repeat the same pattern. Audit all callers, not just the MLP function.

### High: inconsistent model configuration
- Hyperparameter search creates `BEST_CFG`.
- A later cell derives `mk` and `BEST_LB` from `BEST_CFG`.
- The walk-forward confirmation cell then overwrites `mk` with hard-coded values (`dropout=0.2`, `l2=0.0001`, `lr=0.0003`). Verify whether these match the actual selected configuration; do not silently label the run “tuned” if they differ.
- The final two-year holdout separately reads `BEST_CFG`, so it may not be evaluating the same exact settings as the confirmation track.
- Several later cells depend on execution order and pre-existing globals. Build a dependency/order audit and make missing state fail clearly rather than silently use defaults.

### High: overlapping and potentially confusing evaluation tracks
- The notebook has a walk-forward confirmation period, a final two-calendar-year holdout, and a final 60-observation evaluation.
- The final 60-observation cell calls the legacy `walk_forward()` with one test window, so it inherits its boundary-purging issue.
- Determine whether these windows overlap and whether any results were used for model/feature/threshold selection. Keep them distinct and label their roles explicitly.
- The two-year holdout starts at `data_end - 2 calendar years`; verify exact date and whether all labels are fully known before it.
- Never use the two-year or 60-day holdout to tune or choose a model.

### High: simulation and ledger safety
- The simulator's next-open execution and stop behavior require careful price-path and gap validation.
- The ledger cell creates a new in-memory ledger and saves to a fixed default filename; repeated runs may overwrite previous evidence. It then intentionally tampers with an in-memory record as an integrity demonstration. Ensure the saved ledger remains valid and tamper tests operate on a copy.
- The deployment bundle cell deletes existing `model_*.keras` files in `model_bundle` before saving. Require backup/versioning and explicit approval before destructive replacement.

### High: advanced validation and deployment
- The advanced walk-forward function does add a purge using next-label dates, but its threshold calculation and internal fit/validation split still need boundary checks.
- Calibration is fitted on validation predictions; verify validation labels are fully known before the test fold.
- The regime cutoffs must be based only on pre-fold history.
- The deployment bundle uses a chronological 85/15 calibration split and then retrains on all labelled rows. Verify the label horizon, threshold definition, training-through date, metadata, scaler/model compatibility and leakage boundaries.
- Do not create or overwrite a deployment bundle during a read-only audit.

### Experimental three-observation track
This is a separate experiment, not the one-day deployment strategy:
- Target: three-observation forward return normalized by trailing QNT volatility.
- Labels use fold-specific 30th/70th percentile cutoffs from training rows.
- BTC/ETH daily data are fetched at runtime through `yfinance`, aligned by date and forward-filled.
- Audit timestamp/candle alignment, stale values, missingness, survivorship/availability, and whether same-date BTC/ETH closes were actually available at the QNT decision timestamp.
- It must remain separate from the one-day classifier and one-day portfolio simulation.
- Compare only on identical dates and report the actual fold-specific target and baseline definitions.

## 8. Research standards and reporting
For every model and evaluation period, report at least:
- Number of observations and exact date range.
- Target horizon and threshold/quantile construction.
- Class distribution and majority baseline.
- Accuracy, balanced accuracy, macro-F1, per-class precision/recall and confusion matrix.
- BUY/SELL signal count and directional accuracy, with uncertainty intervals where possible.
- Probability metrics such as log loss and calibration where meaningful.
- Portfolio return, max drawdown, Sharpe (with stated annualization), trade count, turnover, fees, slippage and buy-and-hold comparison.
- Sensitivity to realistic costs and a no-skill/randomized benchmark.
- Whether the result is validation, walk-forward confirmation, final holdout, or paper-only.

A 60-observation sample is small. Do not present it as proof of durable edge. Do not infer profitability from classification accuracy alone.

## 9. Expected workflow
1. Read-only inventory and dependency map.
2. Static leakage audit, with exact cell/function references.
3. Verify dataset and environment; do not run the whole notebook until dependencies/data and execution plan are clear.
4. Propose corrections and explain their impact on historical comparability.
5. After approval, make a corrected copy, preserving the original.
6. Run targeted unit tests first (features, label timing, purging, scaling, execution, ledger).
7. Execute the notebook in a clean kernel only if feasible; capture logs and exact package versions.
8. Recompute results from scratch. Do not treat cached outputs as current results.
9. Keep final holdout sealed until the pipeline and model choices are frozen.
10. Deliver a report distinguishing static findings, executed tests and unresolved issues.

## 10. Definition of success
Success is a trustworthy, reproducible research pipeline with honest out-of-sample evidence—even if the result is that the model has no reliable predictive edge. Do not manufacture a better score.
