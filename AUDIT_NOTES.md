# AUDIT_NOTES — QNT_Final_Corrected_Research

Status: **Phase 0 + Phase 1 only (read-only).** Nothing has been executed, edited, or deleted. The only file written is this one.
Date: 2026-11-21. Cell numbers are 0-based indices into the 59-cell notebook.

Labels used: **[static]** = from reading the source; **[cached]** = the notebook's stored outputs (historical artifacts, not proof); **[executed]** = read-only checks actually run in this session.

## 0. Inventory

| Item | Finding |
|---|---|
| Target notebook | `QNT_Final_Corrected_Research(2).ipynb` **does not exist**. I audited `QNT_Final_Corrected_Research.ipynb` (1.38 MB, modified 2026-11-19 16:50). It has 59 cells, which matches the context file. **The user needs to confirm this is the intended file.** |
| Kernel metadata | Python 3.14.6 (Anaconda). The final markdown (cell 58) says "Python 3.12", so the two disagree. |
| Execution counts | Not monotonic: cell 6=1, cell 0=36, cell 22=40, cell 23=23, cell 29=41, cell 56=71. The cached outputs come from several out-of-order sessions. |
| Cached data window | [cached] Cell 4 loaded 3,020 rows. Cell 6 (yfinance) loaded 3,023 rows to 2026-11-18. Cell 12 loaded 3,021 rows to 2026-11-16. Each run saw a different dataset. |
| QNT CSV (current) | [executed] `QNT_USD_1D_clean_New.csv`: 3,024 rows, 2018-08-10 → **2026-11-19**. Columns Date/Open/High/Low/Close/Volume. Dates are tz-naive and monotonic, with 0 duplicates, 0 missing calendar days, 0 NaN, 0 non-positive prices, 0 zero volumes and 0 OHLC inconsistencies. There are 3 daily moves above 50%: 2018-10-24 (+70%), 2026-09-26 (+55%), 2026-09-27 (+87%). In Sept 2026 the close went from 61 to 286. Open equals the previous close (yfinance UTC-midnight convention). 14 days have volume above 20× the 30-day median. |
| BTC/ETH data | No local files. Cell 56 downloads them at runtime with yfinance, so that track is not reproducible offline. |
| Environment | [executed: directory listing only, no Python execution] anaconda3 site-packages: tensorflow **2.22.0rc0** (a release candidate), numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.0, scipy 1.18.0, yfinance 1.8.0, joblib 1.5.3, matplotlib 3.11.0. `requirements.txt` has no version pins. `python` on PATH is the Windows Store stub. |
| model_bundle/ | 5× `model_*.keras`, `scaler.joblib` and `metadata.json` (18 features, lookback 3, T=0.5305, trained_through 2026-11-17, no `atr_extreme`). **This bundle was produced by `QNT_Professional_Feature_Engineering_Final.ipynb`, not the candidate.** The candidate's cell 54 would write 47 features with T=0.5382 [cached]. |
| blockchain_ledger.json | 49 blocks starting 2026-09-30 (JUDGE-FULL). Its forecasts differ from the candidate's cached cell 29 output, so it came from another run or notebook. `run_daily.py` (README) also treats it as the persistent paper ledger. |
| project_ledger.json | Hash chain with 62 blocks [cached]. Cells 0, 31, 33–36 append to it, and `log_file` copies files into `ledger_snapshots/`. |
| Other | Backups in `QNT_BACKUP/` and `.ipynb_checkpoints/`. There are 5 sibling notebooks. `update_qnt_data.py` rewrites the CSV in place (atomically). |

## 1. Cell map

| Track | Cells | Notes |
|---|---|---|
| Setup / env | 0, 1, 3, 5, 9, 10, 11 | Cells 1/5/10 are `%pip install` and would change the environment. Cell 11 sets seeds and TF flags. |
| Data load | 2, 4, 6, 7, 8, 12 | **Cell 2 runs the updater (rewrites the CSV). Cell 6 replaces `df` with a live yfinance download. Cell 7's quality checks run on the yfinance data, not the CSV.** Cell 12 reloads the CSV, so the outcome depends on run order. |
| Features | 13 | BASE_CORE, MR, TECH, AMD, ICT, `fwd_ret`, and `ATR_EXTREME` (computed through TRAIN_END). |
| Setup diagnostics | 14 | Hit-rate table on history through 2026-09-27, which includes the confirmation period. |
| Target / split | 15 | `make_windows`, `make_split`: train <2022, validation 2022–2023. |
| MLP + legacy WF | 16 | `build_model`, `walk_forward`, `cls_report`. |
| Tuning | 17 (epoch curve, lb=5), 18, 19 (16-trial search → `BEST_CFG`), 20 (feature sets), 21 (globals check), 23 (probability-threshold table), 24 (optimizer/batch comparison, result unused), 25 (duplicate of 20) | |
| WF confirmation | 22 | Hard-coded `mk`, `WF["tuned"]` from 2024-01-01 to 2026-09-29, `BEST="tuned"`. |
| Agents / judge / simulator | 26 | `make_ctx`, agents, `judge`, `decide`, `simulate`, `metrics`, `run`, `buy_hold`. |
| Portfolio on confirmation | 27, 28 | Fees, "no spike", and shuffled-probability tests. |
| "Final" window + ledger | 29 | Legacy WF from 2026-09-30 to the end, then the `Ledger` save and tamper test. |
| Config fragments | 30, 37, 38, 39 (`NN_CONFIG`, documentation only) | |
| Classical / DL baselines | 32, 33, 34, 35, 36, 40 | Feature set is BASE only. |
| Error analysis | 41, 42 | Run on `WF[BEST]`. |
| Two-year holdout | 43, 44, 47, 48 | |
| MR diagnostics | 46 | Uses all history. Descriptive only. |
| 60-observation eval | 49 | 741 lines. Legacy WF with default hyperparameters. |
| Advanced layer | 51, 52 | Functions defined but **never called** (the calls are commented out). |
| Deployment bundle | 53, 54 | Deletes `model_*.keras` before writing. |
| 3-obs BTC/ETH experiment | 55, 56, 57 | |
| Notes | 58 | Claims the notebook was not executed and the CSV was absent, but cached outputs exist. |
| Empty | 45, 50 | |

### Hidden-state / order hazards
- **Cell 33** `for name, mk in SK_MODELS.items()` rebinds the global `mk` to a lambda. Any later rerun of 23, 25 or other `**mk` cells raises TypeError, unless cell 22 runs first.
- **Cell 43** overwrites `TEST_START`/`TEST_END` (from cell 37), `ATR_EXTREME` (from cell 13), `backtest_results` (from 41), `LABELS`, `idx`, `fwd`, `P`, `sc` and `cut`. Rerunning 27/28/29/49 after 43 changes the agent filter silently.
- Cell 48 reassigns `INITIAL`/`FEE`. Cell 26 redefines `FEE`, and cell 30 defines a separate `FEES`.
- Cell 54 uses `model_cfg` (from 43) only if it exists, otherwise the defaults. It uses `BEST_EPOCH` (from 17) only if it exists, otherwise 60.
- Cell 15's `S` and cell 17's `BEST_EPOCH` use `LOOKBACK=5`. All later tracks use `BEST_LB=3`.

### Evaluation windows (cached dates, data to 2026-11-16)
| Window | Dates | Role in code | Used for selection? |
|---|---|---|---|
| Validation | 2022-01-01 → 2023-12-31 | Tuning | Yes (as intended) |
| WF confirmation (22) | 2024-01-01 → 2026-09-29 | "confirmation" | **Yes:** `BEST="tuned"` vs "all", plus the cost/spike/random tests |
| "Final" (29) | 2026-09-30 → 2026-11-15 (47 rows) | "final holdout" in the cell 15 comment | Viewed (cached) |
| Two-year holdout (43) | **2024-11-16** → 2026-11-15 (730 rows) | "final holdout" | Overlaps about 22.5 months of the confirmation window and all of the "final" window |
| 60-obs (49) | ≈ 2026-09-19 → 2026-11-18 | "final 60-day OOS" | Starts inside confirmation (Sept spike). Overlaps both of the above. |

## 2. Findings so far ([static] unless noted)

### Critical
- **C1. No clean final holdout exists in the current data.** The two-year holdout (cell 43) overlaps the confirmation window that was used to select `BEST`. The "final" (29) and 60-obs (49) windows sit inside it, and cached results for all of them have already been viewed. Only data after 2026-11-19 (future candles) is truly unseen.
- **C2. Boundary purging is missing in the legacy splits.** Each item below breaks the CLAUDE.md boundary rule. For h=1 the expected numeric impact is small, but the rule still applies.
  - `walk_forward` (cell 16): `trn = idx < fs & finite(fwd)` includes row fs−1, whose label uses Close[fs].
  - `walk_forward_generic` (cell 32): same pattern.
  - `make_split` (cell 15): the last training label uses the first validation close, and the last validation label uses Close of 2024-01-01 (confirmation).
  - Theta: computed from `fwd[idx < start]`, unpurged, in cells 15, 16, 32, 34 and 52.
  - Internal 85/15 splits: unpurged in cells 16, 32, 43, 52 and 54, and in cell 56 with a 3-row overlap for h=3.
  - Callers that inherit the problem: cells 22, 24, 29, 33, 35 and 49.

### High
- **H1. Look-ahead in `ATR_EXTREME`.** Cell 13 computes it from `d.loc[:TRAIN_END]`, which covers all of 2024–2026-09 including the spike. It feeds `make_ctx` → agents/judge for the confirmation portfolio (27/28) and cell 29. Cell 43 later redefines it.
- **H2. Model configuration differs between tracks.**
  - Confirmation (22): hard-coded `mk` = {0.2, 1e-4, 3e-4}. This **matches** the cached `BEST_CFG` (lb 3), so the lead is rejected on values, but the hard-coding can drift if the search is rerun.
  - Two-year holdout (43): reads `BEST_CFG`, with epochs defaulting to 100.
  - **60-obs (49): explicitly uses the `build_model` defaults (0.3, 1e-3, 1e-3).**
  - Keras_MLP baseline (35): defaults.
  - Deployment (54): `model_cfg` if present, fixed epochs = `BEST_EPOCH` (taken from the lb=5 curve), no early stopping on the final fit.
  - Experiment (56): hard-coded.
- **H3. Running cells changes files and data.** Cell 2 rewrites the CSV. Cell 6 swaps in live data. The `%pip` cells change the environment. Cells 0, 31 and 33–36 write to `project_ledger.json`/`ledger_snapshots/`. Cell 36 logs the wrong notebook name.
- **H4. The ledger can be overwritten.** Cell 29's `ledger.save()` writes to `blockchain_ledger.json` by default, which is the file `run_daily.py` treats as the persistent paper ledger. A rerun destroys the existing 49-block chain. The tamper test runs after the save on the in-memory chain, so the saved file stays valid but the global `ledger` is left invalid.
- **H5. The deployment bundle can be destroyed, and its provenance doesn't match.** Cell 54 runs `os.remove` on every `model_*.keras` with no backup. The bundle on disk comes from a different notebook (18 vs 47 features). The temperature is fitted on models trained on 85% of the data, then applied to models retrained on 100% with fixed epochs. The metadata has no `atr_extreme`, data hash, package versions or model config.
- **H6. Buy-and-hold is misaligned in the 60-obs cell.** In cell 49, `buy_hold(preds_60.index)` buys at the Open of decision day t (one session before the strategy's t+1 fill) and values on decision dates. Its return is measured from `bh_60.iloc[0]`, while the strategy's is measured from INITIAL. Cells 27 and 48 align correctly.

### Medium
- **M1. The validation window is reused heavily.** The 2022–2023 window serves as the early-stopping set inside `evaluate_config`, for epoch choice (17), for the 16-trial search (19), for feature-set comparisons (20/25) and for the probability-threshold table (23). The best balanced accuracy is 0.411 against 0.333 chance [cached], which is selection-biased.
- **M2. The advanced WF (52) is only partly fixed and was never run.**
  - Fixed: the outer purge.
  - Not fixed: theta, the inner split, and temperature fitted on the early-stopping set.
  - The 0.45/0.12 abstain cutoffs are not validated.
  - It has no outputs.
- **M3. The experiment (56) has a scaling bug and leaks slightly at the end.**
  - `_scaled_windows` clips **raw** features to ±5 *before* RobustScaler. This saturates `rsi14` (0–100), `days_since_sweep` (0–30), volume ratios, etc. The comment and cell 58 say "after scaling".
  - The last fold's test labels extend 3 days past TRAIN_END.
  - The BTC/ETH same-date close is plausibly simultaneous (all yfinance UTC 00:00) but unverified. `ffill` can carry stale values. The download is not hashed.
- **M4. Model comparisons don't use the same setup.**
  - Cells 32–35 use `FEATURES=BASE` (24 features), while the tuned MLP uses 47.
  - The Keras models use step 60, while the tuned MLP uses 30.
  - `WF["tuned"]` is missing from the comparison table.
  - Log-loss and calibration metrics are absent from the main tracks.
- **M5. Simulator issues (cell 26).**
  - Repeated BUY signals add to the position and reset the averaged stop, so cumulative risk can exceed 2%.
  - The equity series has no initial point, so the first day is missing from DD/Sharpe.
  - Open positions are not liquidated at the end, for either side.
  - Turnover, fees and slippage are not reported.
  - The stop is checked on the entry session's Low (an OHLC path assumption).
  - Gap-through-stop fills at the open, which is correct.
- **M6. The agent rules may be tuned on test-period data.** Cell 14's setup statistics include the confirmation period. The agent weights and judge thresholds are hand-set and their origin is undocumented.
- **M7. One test in cell 28 is a no-op.** The "without Sept 2026 spike" test uses `preds.loc[:"2026-09-30"]`, but preds already end on 2026-09-29, so it compares a series with itself. The Sept 2026 move (+370%) dominates any window that touches it.
- **M8. The environment is not reproducible as recorded.** It runs a TF release candidate on Python 3.14, the docs claim 3.12, and nothing captures versions.

### Low
- The `loc[:TRAIN_END]` slice includes TRAIN_END.
- `acc` warm-up: the rolling(90) quantile gives NaN, so the first 90 rows read 0.
- Folds step by rows but end by calendar days. This is harmless only because there are no gaps.
- Duplicate cells: 20/25, and 4/12.
- Empty cells: 45 and 50.
- `feature_importance_stability` uses an EarlyStopping callback with no validation data, so it does nothing, and its training is unpurged.
- Cell 58's "not executed" statement contradicts the cached outputs.

### Verified causal [static]
- All BASE_CORE/MR/TECH/AMD/ICT features use data at or before the close of t. The only `shift(-k)` uses are labels and diagnostics. There is no `bfill`.
- ICT pivot: `is_sh.shift(K)` at t refers to a pivot at t−K, whose centered window needs High[t−2K..t], so the pivot is not visible before t. `last_sh`/`last_sl` use `ffill` after confirmation, and BOS uses `last_sh.shift(1)`. `pd_pos`, FVG, OB, sweeps and `acc` are all trailing.
- The two-year holdout (43) training purge is correct (`next_dates < TEST_START`), and its theta comes from purged training rows.
- The advanced WF outer purge is correct. The regime cutoffs use data before the fold only.

## 3. Lead verdicts
| Lead | Verdict |
|---|---|
| legacy WF missing next_date purge | **Confirmed** |
| 85/15 split unpurged | **Confirmed** (all tracks) |
| theta includes boundary row | **Confirmed** (15, 16, 32, 34, 52) |
| `walk_forward_generic` same issue | **Confirmed** |
| advanced WF theta/inner split | **Confirmed** (outer purge is OK) |
| cell 22 `mk` ≠ `BEST_CFG` | **Rejected on cached values** (they match). It is still fragile hard-coding. |
| holdout/60/confirmation overlap | **Confirmed** |
| 60-obs uses legacy WF | **Confirmed**, also with default hyperparameters |
| bundle deletes models | **Confirmed** |
| ledger fixed filename / tamper | **Confirmed**. The saved file is valid; the in-memory `ledger` is left tampered. |
| bundle metadata consistency | **Fails**. The disk bundle is from another notebook. |
| `NN_CONFIG` inactive | **Confirmed** |
| 3-obs track separate | **Confirmed** separate, with a raw-clipping bug |

## 4. Decisions / open questions
- Is `QNT_Final_Corrected_Research.ipynb` the intended "(2)" file?
- Holdout policy given C1. Options:
  - (a) Declare all of 2024-01-01 → 2026-11-19 "used" and treat only future candles as the sealed test.
  - (b) Redefine the roles: confirmation ends before a chosen date, and the remainder becomes a holdout that is never inspected again. Its status would have to be reported as **compromised**, because it has already been viewed.

## 4b. User decisions (2026-11-21, session 2)
- The target notebook is `QNT_Final_Corrected_Research.ipynb` (confirmed).
- The user asked for a test from 1 Oct to 30 Nov 2026, reporting the final portfolio value, then paper trading through the rest of November. They approved running whatever is needed.

## 4c. PRE-REGISTERED Oct–Nov protocol (written BEFORE any result was computed)
- **Model**: notebook MLP `build_model`, features `BASE+AMD+ICT` (47, the notebook's frozen choice), `THETA_MULT=0.5`, h=1.
- **Config selection**: rerun the notebook's 16-trial random grid (same `random.Random(0)` order) with purged code.
  - Train on labels whose outcome is before 2022-01-01.
  - Early-stop on a purged inner 15% of training. *Change: the original early-stopped on the validation window itself.*
  - Score balanced accuracy on validation decisions 2022-01-01..2023-12-31 whose outcome is before 2024-01-01, mean of 3 seeds.
  - The top trial is frozen. Nothing from 2024 onward is used for selection.
- **Frozen model**:
  - Boundary B = 2026-09-30, the first test decision date (decision at the 30 Sep close fills at the 1 Oct open).
  - Training uses every label with outcome before B. Theta and `ATR_EXTREME` (95th percentile of `atr_pct`) come from rows before B.
  - RobustScaler is fit on the inner-fit rows. Early stopping uses a purged inner 15% split.
  - 5-seed ensemble, ≤100 epochs, patience 10, batch 64.
  - **No retraining during the test.**
- **Portfolio**: notebook simulator rules, unchanged.
  - USD 1,000,000; fee 0.1% and slippage 0.05% per side.
  - Fill at next open, ATR stop, 2% risk sizing, long/cash only. Mode **FULL** (MLP + agents + judge) is the headline.
  - NN-only, AMD-only, buy-and-hold (same first fill and same valuation dates) and always-HOLD are reported as comparisons, not alternatives to pick from.
  - Valuation is mark-to-market at the last available close; the liquidation value is also reported.
- **Window status**:
  - Decisions 2026-09-30 → 2026-11-18: **previously viewed** (cached cells 29/43/49 covered them). These are not sealed evidence.
  - Decisions from 2026-11-19 onward: **sealed forward paper test.** The model is frozen before those outcomes exist.
- **No changes** to model, thresholds, agents or costs after results are seen. If a bug forces a change, it is logged here with the reason.

## 4d. Phase 7 changes (2026-11-21)
- **Backups**: `AUDIT_BACKUP_20261121/` holds the notebook, CSV, both ledgers and model_bundle, with `SHA256SUMS.txt`. The original notebook hash `3d465fc7…` is unchanged.
- **`qnt_audit/qnt_core.py`**:
  - Feature code is ported verbatim from cell 13.
  - Adds explicit `outcome_date`, `eligible_before` and a purged inner split.
  - The simulator is the cell 26 rules with an explicit `atr_extreme`, and it reports fees, slippage, turnover and liquidation value.
  - The ledger is append-only and saved atomically.
- **`qnt_audit/test_qnt_core.py`**: 33 tests.
- **`qnt_audit/train_freeze.py`**: purged validation search, then the frozen bundle in `paper_bundle_frozen_20260930/`. It refuses to overwrite.
- **`qnt_audit/paper_forward.py`**:
  - Deterministic replay of the frozen model.
  - `--update` snapshots the CSV into `data_snapshots/`, then calls the updater.
  - Appends to `paper_ledger_frozen_20260930.json` and stops if a replayed record differs from the ledger.
  - **`qnt_audit/run_paper_daily.ps1`**: daily wrapper.
- **`qnt_audit/make_audited_notebook.py`** creates `QNT_Final_Corrected_Research_AUDITED.ipynb`: 51 exact-match patches marked `[AUDIT]`, outputs cleared, plus a notice cell and a report-display cell.
- **Not changed (documented instead)**:
  - Agent weights and judge thresholds.
  - The pyramiding rule (M5).
  - Cells 17/18/23 still early-stop on the validation window; they are diagnostics only.
  - The temperature approximation in the bundle cell.
  - Existing `model_bundle/`, `blockchain_ledger.json` and `project_ledger.json` were not touched. The audited notebook writes to `project_ledger_audited_run.json`, `ledgers/` and `model_bundle_audited_<ts>/`.

## 4e. Frozen-model results (executed 2026-11-21)
- **Frozen config** (purged search, top of 16): lookback 3, dropout 0.3, l2 0.01, lr 3e-4.
  - Validation balanced accuracy 0.403 ± 0.016 against 0.333 chance. The top three trials (0.403/0.395/0.394) are within noise.
  - The chosen trial ran the full 100 epochs without early stopping.
  - It differs from the original cached `BEST_CFG` (0.2/1e-4/3e-4, 3rd here). The difference comes from the purge and from early stopping on the inner split instead of the validation window.
- **Frozen model**: trained on outcomes through 2026-09-29. theta = 0.0333, ATR_EXTREME = 0.1935. Training classes S/H/B = 602/1681/648. Epochs run: 86/76/71/78/78.
- **Portfolio, FULL mode**: USD 1,000,000 → **USD 944,758.80 (−5.52%)** at the 2026-11-20 close.
  - Max drawdown −5.52%. 9 executions, 2 closed trades. Fees $1,006, slippage $503.
  - Buy-and-hold: USD 486,033 (−51.40%). NN-only −3.36%. AMD-only 0 trades.
  - Shuffled-probability benchmark: median −1.69%, and the real run beats only 2%. **The model adds no value over random timing.** The loss is small only because the 2% risk sizing keeps exposure low (≤ about 20% of cash per entry) while QNT fell about 50%.
- **Classification, 50 labelled decisions 2026-09-30..11-18**:
  - Accuracy 0.36, against a majority baseline of 0.52. Balanced accuracy 0.349, macro-F1 0.339. Log loss 1.19, against 1.02 for the in-window prior.
  - Directional accuracy 16/31 = 0.516, 95% CI [0.33, 0.70].
  - This window was **previously viewed**. The sealed forward part had 1 HOLD decision as of 2026-11-21.
- **Data**: CSV updated to 2026-11-20 (3,025 rows). The pre-update snapshot is in `data_snapshots/`, and the ledger replay matched every earlier record.

## 4f. PRE-REGISTERED strategy research (written before any computation, 2026-11-21)
The user asked whether ICT/AMD suit QNT and whether better strategies exist.
- **Data**: decisions before 2026-09-30, with outcomes before 2026-09-30. **Oct–Nov 2026 is not used for any choice.**
- **ICT/AMD flags**:
  - Report the signed forward return at h = 1/3/5 against the unconditional base rate, with binomial and t tests and Benjamini–Hochberg q across all flag×horizon tests.
  - Check sign stability over 2018-09..2021, 2022–2023 and 2024..2026-09.
  - Long-only hold-h backtest net of 0.15% per side.
- **Alternative strategies**: textbook parameters fixed in advance, long/cash only. Decide at close t, hold open(t+1)→open(t+2), cost 0.15% per side on position changes.
  - Buy & hold.
  - SMA 50/100/200 trend.
  - SMA 20/50 cross.
  - Donchian 20/10.
  - Time-series momentum 30/90.
  - RSI(2)<10 above SMA200, with exit above SMA5.
  - Vol-targeted SMA50 (40% annual vol target, cap 1×).
  - ICT/AMD composite, hold 3 days.
- **Selection rule (fixed now)**: a strategy qualifies for the parallel paper test only if both hold:
  - its net Sharpe is above 0 in **all three** sub-periods;
  - its full pre-test Sharpe is at least buy-and-hold's, and its max drawdown is better than buy-and-hold's.
  - If several qualify, take the highest *minimum* sub-period Sharpe. If none qualify, nothing is added.
- **Paper test for the selected strategy**: decisions from 2026-11-21 onward only. Its Oct–Nov history may be shown afterwards but labelled "previously viewed, not used for selection". It never replaces the pre-registered MLP result.

## 4g. Strategy research results (executed 2026-11-21; details in audit_results/strategy_research_report.md)
- **ICT/AMD**: only 2 of 60 flag tests survive BH q < 0.10, both `dist_down` (bearish, h = 3/5, stable in all three periods).
  - The ICT/AMD long composite returned −67% with negative Sharpe in 2022–23 and 2024–26. **It is not suitable as an entry signal for QNT.**
- **Alternatives**: no strategy met the pre-registered rule, because buy-and-hold's pre-test Sharpe of 1.05 is inflated by 2021 and the Sept 2026 spike. **Nothing was added to the paper test.**
  - Donchian 20/10 (Sharpe 0.90, max DD −66%) and the vol-targeted SMA50 (DD −45%) are the best candidates for *future* research.
- Oct–Nov performance of the alternatives was deliberately not computed, to avoid selection on the test window.
- The first notebook execution was stopped from the user's side by accident. It was restarted on the CSV through 2026-11-20 (sha256 b61cc034…).

## 4h. PRE-REGISTERED new model notebook `QNT_Trend_Regime_Model.ipynb` (written before it was run, 2026-11-21)
**Disclosure**: designed on 2026-11-21, after the designer had seen that QNT fell about 51% over Oct–Nov 2026. Its Oct–Nov result is therefore **post-hoc and contaminated by design knowledge**, and must not be presented as a clean test. The only clean evidence is decisions from 2026-11-22 onward.
- **Target** (binary): y_t = 1 if Open[t+1+H]/Open[t+1] − 1 > 0, which matches the next-open execution. The outcome date is t+1+H, and every split is purged on it.
- **Features**: fixed set, no feature selection.
  - QNT trend: close/SMA20, SMA50, SMA100, SMA200 − 1; Donchian-20 position; TSMOM 30/90; drawdown from the 90-day high.
  - QNT volatility: rv20, the rv10/rv60 ratio, atr_pct, rsi14, volume_z20.
  - AMD/ICT: `dist_down`, `bos_up`.
  - BTC (yfinance, UTC daily bars like QNT; snapshot hashed): BTC close/SMA50 − 1, BTC ret5, BTC rv20, QNT−BTC 30-day relative return.
- **Grid** (21 configs), chosen on validation balanced accuracy:
  - H ∈ {1, 3, 5};
  - LogisticRegression C ∈ {0.01, 0.1, 1} (balanced weights, standardized);
  - HistGradientBoosting depth ∈ {2, 3} (lr 0.05, 200 iterations, l2 1.0);
  - RandomForest min_leaf ∈ {20, 50} (300 trees, balanced_subsample).
  - Training uses outcomes before 2022-01-01. Validation decisions are 2022-01-01..2023-12-31 with outcomes before 2024-01-01. Ties go to the simpler model, in the order LR < HGB < RF.
- **Confirmation**: walk-forward with 30-day refits over 2024-01-01..2026-09-29, outcomes before 2026-09-30. **Reported only; no reselection.**
- **Test**: one model fit on all outcomes before 2026-09-30, then frozen. Decisions from 2026-09-30.
- **Portfolio rule** (fixed):
  - Long/cash only. Weight = 1[P(up) > 0.5] × min(1, 0.40 / rv20_annualised).
  - Rebalance at the next open only if |Δweight| > 0.10 or the signal flips.
  - Fee 0.10% + slippage 0.05% per side. USD 1,000,000, marked at the close.
- **Baselines**: majority class, always-up, buy-and-hold, SMA50 vol-target (no model), Donchian 20/10, always cash, and a shuffled-signal benchmark (200 runs).
- The results are reported as they come out. If accuracy ≤ 50%, the model fails to beat its baseline, or the portfolio loses money, that is reported as-is.

## 4i. Trend-regime notebook results (executed 2026-11-21; `QNT_Trend_Regime_Model_executed.ipynb`)
- **Selection** (validation 2022–23): H=5, LogisticRegression with C=0.01. Balanced accuracy 0.555, accuracy 0.583 against a majority baseline of 0.558, p = 0.095.
- **Confirmation** (2024-01..2026-09, 997 decisions):
  - Accuracy 0.543, *below* the majority baseline of 0.569. Balanced accuracy 0.505. **No classification skill.**
  - Portfolio +38.4% with max DD −22%, against buy-and-hold +88.8% (DD −66%), Donchian +98.2%, and the no-model SMA50 vol-target +36.1%.
- **Frozen test, post-hoc window** (decisions 2026-09-30..; data to 11-20):
  - Accuracy 0.37 against a majority baseline of 0.72, on 46 labelled decisions. Balanced accuracy 0.33.
  - Portfolio **USD 933,215 (−6.68%)**, against the no-model vol-target at −5.89%, Donchian at −26.99%, buy-and-hold at −51.40%, and cash at 0%. It beats 66% of shuffled signals.
  - It does **not** beat the pre-registered MLP's −5.52%.
- **Conclusion**: no tested design shows predictive skill on QNT at 1–5 day horizons. Per protocol, nothing was retuned after these numbers. Bundle saved in `paper_bundle_trend_regime_20260930/`.

## 4j. Integrity notebook, automation and dashboard (executed 2026-11-21)
- **User request**: keep tuning until the test is profitable. **Declined**: it would be selection on the test window, which CLAUDE.md forbids. Integrity evidence and automation were added instead.
- **Why the user's notebook showed buy-and-hold +156.8%**: the cell 49 window started on 2026-09-17, at a price of 61, before the run-up to 286. Buy-and-hold from the 1 Oct open is −51.4%. Nothing differs in the method; it is the start date.
- **`QNT_Integrity_Checks.ipynb`** (executed copy `_executed`): **12/12 checks pass**.
  - A model retrained from a CSV truncated on 2026-09-29 reproduces the frozen test predictions exactly (max |dp| = 0). Theta, ATR_EXTREME and the scaler are identical.
  - Feature causality on 30 dates: zero difference.
  - Placebo (shuffled-label) models: balanced accuracy 0.348 ± 0.022, against 0.405 for the real labels.
  - The best of 16 validation configs, 0.403, is above the selection-noise level of 0.387.
  - Decay: training 0.625 → validation 0.403 → test 0.338.
  - Also included: the buy-and-hold start-date table, and ledger validity, replay and tamper checks.
- **Automation**:
  - `qnt_audit/run_paper_daily.cmd` (and `.ps1`): update + MLP replay and ledger → trend notebook replay → `trend_ledger_sync.py` (append-only `paper_ledger_trend_regime_20260930.json`). Tested and idempotent.
  - The Windows scheduled task was **not** registered by Claude (it is a persistent system change, and the PowerShell bypass was blocked). The user has the command.
- **Dashboard**: `streamlit run qnt_audit/dashboard_paper.py` shows equity curves, both ledgers with chain validation, trades, integrity checks and the report. Verified with Streamlit AppTest: no exceptions.

## 5. Tests run (this session)
- [executed] `qnt_audit/test_qnt_core.py`: **33/33 pass**. Covers feature causality on real data at 26 cut dates, the ICT pivot delay, label timing and purge for h=1 and h=3, theta scope, the 10 simulator cases, and ledger round-trip, tamper-on-copy and resume.
- [executed] `train_freeze.py`; log in `audit_results_train_log.txt`.
- [executed] `paper_forward.py`, run twice: before and after `--update`.
- [executed, in progress] the audited notebook via nbconvert in a clean kernel. Log: `audit_results/notebook_execution_log.txt`.
- Read-only Python (Anaconda, `-I`) to parse the notebook JSON and summarize cells and cached outputs.
- Read-only pandas quality checks on the CSV.
- Directory listing of site-packages.
- No notebook execution, no training, no file edits other than this note.

---
# 6. COST (Costco) project — asset change (2026-11-21)
The professor approved switching the project from QNT/USD to **Costco Wholesale (COST)**, per the user. The QNT results above stay as they are; they are a separate, closed study.

## 6a. PRE-REGISTERED COST protocol (written BEFORE any COST data was downloaded or any result computed)
**Disclosure**: the user has looked at the COST price chart ("bullish"), and the assistant broadly knows COST rose strongly from 2021 to 2025. Nobody has seen any model output on COST. All selection uses data before 2016, so that knowledge cannot steer selection. The holdout is still labelled "price path broadly known, model-blind".
- **Data**: yfinance `COST` and `^GSPC` (S&P 500, the market context in place of BTC). Daily bars, `auto_adjust=True`, which adjusts for splits and dividends so returns are total return.
  - Start 1986-01-01. The last bar used is the last complete session, 2026-11-20 (Fri).
  - The raw download is snapshotted with a sha256 hash in `data_snapshots/`.
  - If there are bad OHLC rows, non-positive prices or duplicates, **stop and report**. Nothing is imputed.
  - Rows are NYSE trading days, so there are no calendar gaps to check. Every window and shift counts rows (trading days).
- **Timing**: decide at the close of t, fill at the open of t+1. COST and ^GSPC both close at 16:00 ET, so the ^GSPC value at t is known at the close of t.
- **Windows (decision dates)**:
  - Selection training: outcome < 2012-01-01.
  - Validation (selection only): 2012-01-01..2015-12-31, outcome < 2016-01-01.
  - Confirmation (report only, no reselection): 2016-01-01..2020-12-31.
  - **Holdout (run ONCE, script-locked)**: 2021-01-01 → the last decision with a known outcome.
  - Forward paper: decisions from 2026-11-20 onward.
- **Refit scheme** (confirmation and holdout): the config is frozen from validation. Each calendar year Y is refit on all labels with outcome < Jan 1 of Y; theta and ATR_EXTREME (95th percentile of atr_pct) are also taken from rows before Jan 1 of Y. Year Y is then predicted with that model, and no other change is made. A single portfolio runs continuously across each window.
- **Track A — the current MLP, ported unchanged**:
  - 47 features (`ALL_FEATURES`, row-based definitions kept as they are; e.g. `liq_wk_*` uses 7 rows), 3-class h=1, THETA_MULT 0.5.
  - The same 16-trial grid (`random.Random(0)`), 3 seeds, scored on validation balanced accuracy.
  - Purged inner 85/15 early stopping, RobustScaler fit on the inner-fit rows, 5-seed ensemble.
  - Portfolio: `qnt_core.simulate` FULL mode (agents and judge unchanged) as the headline; NN-only and AMD-only for comparison.
- **Track B — the trend-regime model, ported**:
  - The same 19 features, with BTC replaced by ^GSPC: `spx_sma50_gap`, `spx_ret5`, `spx_rv20`, `rel30_cost_spx`.
  - The same binary next-open target with H ∈ {1, 3, 5} and the same 21-config LR/HGB/RF grid.
  - Same rule: weight = 1[P > 0.5] × min(1, 0.40 / rv20), band 0.10.
  - **rv is annualised with √252** (a correction for a stock; QNT used √365).
- **Costs**: unchanged and conservative for a liquid stock, 0.10% fee + 0.05% slippage per side. USD 1,000,000.
- **Metrics**:
  - Class balance, accuracy against majority/always-up baselines, balanced accuracy, macro-F1, per-class precision/recall, confusion matrix, log loss, Brier score.
  - Directional accuracy, signal count, turnover, fees, slippage, return, max DD, Sharpe (√252), exposure.
- **Baselines**: buy-and-hold (same first fill and dates), always cash, SMA50 vol-target, Donchian 20/10, and 200 shuffled-signal runs.
- **Honesty rule**: COST had a strong uptrend, so a long/cash strategy that sits in cash part of the time will probably **trail buy-and-hold** on return. That will be reported as-is. Nothing is retuned after the confirmation or holdout numbers are seen.

## 6b. COST selection results (executed 2026-11-21; validation 2012–2015 only)
- **Data** (executed): COST has 10,172 rows (1986-07-09 → 2026-11-20), sha256 `83493619…`. ^GSPC sha256 `320eef66…`. There are no integrity problems, and every COST date is present in ^GSPC. Feature rows: 9,934 (from 1987-06-17).
  - Causality check on 15 cut dates: max |diff| = 0.
  - Track B purge check: OK.
- **Track B frozen**: H=1, HistGradientBoosting with depth 2. Validation balanced accuracy 0.543, accuracy 0.550, p(accuracy > majority) = 5e-7.
  - This is the best of 21 configs. Next best: H=5 HGB(2) at 0.541 and H=5 HGB(3) at 0.535. LR sits at ≤ 0.516, and below 0.5 for H=3/5.
- **Track A frozen**: lookback 20, dropout 0.5, l2 0.01, lr 3e-4. Validation balanced accuracy **0.352 ± 0.008**, against 1/3 chance.
  - The 16 trials range from 0.336 to 0.352, so **the MLP shows essentially no skill on validation**. It is still carried forward per protocol.
- Results files: `cost_project/results/A_validation_search.csv`, `B_validation_search.csv`, and `cost_project/frozen/config_*.json`.

## 6c. COST confirmation results, 2016–2020 (executed 2026-11-21; yearly refits, frozen configs, report only)
1,259 decisions (2016-01-04..2020-12-31). Buy-and-hold: **+166.5%** (CAGR 21.6%, max DD −22.0%, Sharpe 1.03).
- **Track B (HGB depth 2, H=1)**: the validation edge **did not hold**.
  - Accuracy 0.492 against a majority/always-up baseline of 0.549 (p = 1.0). Balanced accuracy 0.486, log loss 0.697.
  - Portfolio +13.0% (Sharpe 0.23, DD −22.7%). 308 trades cost **$428k in fees and slippage**.
  - It beats 99% of shuffled signals, but **that is a turnover artifact**: shuffled signals flip more often and pay more costs. It is not evidence of timing skill.
  - The no-model SMA50 vol-target made +45.8% and Donchian 20/10 +48.1% (Sharpe 0.68, DD −16.4%).
  - Checked: Donchian's exposure equalling the model's (56.87% each) is a coincidence, 716 of 1,259 days for both.
- **Track A (MLP + agents)**: **no skill**.
  - Accuracy 0.681 against a majority baseline of 0.714. Balanced accuracy 0.369, log loss 0.834 against a prior of 0.795. Directional accuracy 0.497 on 151 signals.
  - FULL mode +10.6% (Sharpe 0.25, DD −17.6%, 60.8% exposure), NN-only +21.6%, AMD-only +8.8%.
  - It beats only 17% of shuffled-probability runs.
- **Verdict**: neither pre-registered model beats buy-and-hold or its classification baseline in confirmation. The holdout (2021→) has **not** been run, and the lock file does not exist yet.

## 6d. PRE-REGISTERED COST v2 (written BEFORE any v2 number was computed, 2026-11-21)
**Why v2**: in confirmation, both v1 models trailed buy-and-hold badly. Their losses came from stepping out of the market and from turnover. The user delegated the choice; the decision was to keep the holdout sealed and add one pre-registered redesign.
**Disclosure**:
- v2 is designed after seeing the 2016–2020 v1 results. This is allowed, because that window is now design data.
- The designer broadly knows COST rose strongly from 2021 to 2025, which favours long-biased designs. That knowledge is a contamination risk and is stated here. The long bias is also justified by 2012–2020 alone: buy-and-hold Sharpe 1.03 versus 0.23–0.68 for every timing rule.
- **Goal**: a better *risk-adjusted* result than buy-and-hold (Sharpe and max drawdown), not a higher raw return.
- **Candidates (fixed list, no others)**. All are long-only, decide at close t, fill at the next open, use the Track-B simulator with band 0.10, and pay 0.10% fee + 0.05% slippage per side.
  - V1 `SMA200 filter`: w = 1 if Close > SMA200, else 0.
  - V2 `SMA200 half`: w = 1 if Close > SMA200, else 0.5.
  - V3 `Vol-target 25%`: w = min(1, 0.25 / rv20), with rv annualised √252.
  - V4 `Risk overlay HGB`: a classifier for crash risk, y = 1 if Open[t+21]/Open[t+1] − 1 < −5% (outcome date t+21, purged on it).
    - Model: HistGradientBoosting (depth 2, lr 0.05, 200 iterations, l2 1.0, balanced) on the 19 Track-B features.
    - Weight: w = 1 if P(risk) < 0.5, else 0.5. Yearly refits on outcomes before Jan 1.
  - V5 `Risk overlay LR`: the same, with standardized LogisticRegression (C = 0.1, balanced).
- **Selection data**: decisions 2012-01-01..2020-12-31, outcomes before 2021-01-01, in two sub-periods: S1 = 2012–2015 and S2 = 2016–2020. Each candidate runs its own portfolio per sub-period, against buy-and-hold over the same dates.
- **Selection rule (fixed now)**: a candidate qualifies only if, **in both S1 and S2**, its Sharpe ≥ buy-and-hold's Sharpe **and** its max DD is less severe than buy-and-hold's.
  - Among qualifiers, pick the highest *minimum* sub-period Sharpe; ties go to the lower V number (the simpler one).
  - **If none qualifies, the v2 recommendation is plain buy-and-hold**, and that is reported.
- **Holdout (single run)**: one command runs v1 Tracks A/B, the selected v2 strategy, and buy-and-hold over decisions 2021-01-01 → end, and writes HOLDOUT_LOCK.
  - The non-selected v2 candidates may be shown afterwards, clearly labelled "not selected – info only". They are never promoted.
  - Nothing is retuned afterwards.

## 6e. COST v2 selection results (executed 2026-11-21; 2012–2020 only; `cost_project/results/v2_selection_2012_2020.csv`)
| Strategy | S1 Sharpe / DD | S2 Sharpe / DD | Qualifies |
|---|---|---|---|
| Buy&Hold | 1.306 / −12.9% | 1.028 / −22.0% | (benchmark) |
| V1 SMA200 filter | 0.881 / −17.4% | 0.575 / −21.0% | no |
| V2 SMA200 half | 1.118 / −14.3% | 0.840 / −18.7% | no |
| V3 Vol-target 25% | **1.300** / −12.8% | 1.095 / −18.9% | **no**: S1 Sharpe is 0.006 below B&H |
| V4 Risk overlay HGB | 1.285 / −12.7% | 0.996 / −16.2% | no |
| V5 Risk overlay LR | 1.275 / −13.2% | 1.001 / −22.2% | no |
- The risk-overlay base rate was 7.3%: HGB flags 8.7% of days, LR flags 3.8%.
- **The pre-registered rule selects nothing, so the v2 recommendation is plain buy-and-hold.** V3 was a near miss in S1, and **the rule was not relaxed after the fact**.
- The holdout is to be run once, per §6d.

## 6f. COST HOLDOUT results (executed ONCE 2026-11-21; decisions 2021-01-04..2026-11-20; `frozen/HOLDOUT_LOCK.json` written)
Buy-and-hold: USD 1M → **3.09M** (+208.8%, CAGR 21.2%, max DD −31.4%, Sharpe 0.98).
- **Track A, MLP + agents, FULL mode**: 1M → **1.82M** (+82.3%, CAGR 10.8%). **Max DD −12.4%, Sharpe 1.07.**
  - 41% exposure, 109 executions, $94k in fees and slippage. It beats 96% of the 200 shuffled-probability runs.
  - **Classification shows no skill**: accuracy 0.524 against a majority baseline of 0.612, balanced accuracy 0.346, log loss 1.00 against a prior of 0.93, directional accuracy 0.48 on 370 signals.
  - The Sharpe and drawdown edge therefore comes mainly from the 2% risk sizing and ATR stops (low exposure), not from forecasting.
  - It is **not consistent**: the same design had Sharpe 0.25 in the 2016–2020 confirmation. The 96% shuffle result is one of several tests, uncorrected, so it is *not established*.
  - NN-only made +107.6% (Sharpe 1.05, DD −14.8%), AMD-only +35.7%.
- **Track B, HGB trend classifier**: 1M → 0.80M (−20.2%, DD −39.5%, Sharpe −0.13). 377 trades cost **$476k** in fees and slippage.
  - Accuracy 0.504 against an always-up baseline of 0.535. **It fails.**
  - Donchian 20/10 (no model) made +141.8% (Sharpe 1.12, DD −18.8%), and SMA50 vol-target +65.3%.
- **v2 selected = buy-and-hold** (above).
- **Not selected, info only, never promoted**: V3 vol-target +208.4% (Sharpe 1.04, DD −25.1%), V5 +198.3% (1.04, −22.4%), V4 +176.8% (1.01, −21.3%), V2 +117.3%, V1 +51.9%.
- **Verdict**: no model beats buy-and-hold on return. Track A's FULL mode cut the drawdown from −31% to −12% and slightly raised the Sharpe in the holdout, but its classification has no skill and it underperformed in confirmation. It is a risk-control effect, not a forecasting result.
- **Forward**: decisions from 2026-11-20 on are the sealed paper test. The pending signal at 2026-11-20 is A probabilities S/H/B = 0.32/0.42/0.26 and B P(up) = 0.70.

## 6g. COST notebook + connection to the ORIGINAL ledgers (executed 2026-11-21)
- **Notebook**: `COST_Research_Pipeline.ipynb` (project root). It checks data integrity and causality, then shows the frozen configs, every result table, the holdout equity chart and the pending forward signal. It does not retrain, and the holdout stays locked.
- **The user's ruling: use only the original ledgers, with no new ledger files.**
  - `blockchain_ledger.json` holds decisions. The notebook appended 2,737 `COST-JUDGE-FULL` blocks tagged `asset=COST` and `phase` (1,259 confirmation-backtest plus 1,478 holdout-backtest decisions).
    - The hash rule is identical to the original notebook's `Ledger` class (cell 29). Writes are atomic and the chain is validated before and after.
  - `project_ledger.json` holds the history. Using the user's `project_ledger.Blockchain`, the notebook logged the COST data, scripts, configs, summaries, the notebook and this file as FILE events with snapshots, plus 6 STEP events keyed by `step_key` so they are written once.
- **Verified**:
  - The original 49 QNT blocks and 77 project blocks are byte-identical to `AUDIT_BACKUP_20261121/`.
  - A re-run adds 0 decision blocks (2,737 already present). Only the notebook's own new version is logged as a FILE event.
  - Both chains are valid.
- **Still to decide (not deleted, approval needed)**: the earlier QNT-only ledgers `paper_ledger_frozen_20260930.json` and `paper_ledger_trend_regime_20260930.json`, which are written by `qnt_audit/run_paper_daily.*`.

## 6h. Ledger roles fixed by the user (2026-11-21)
- **`blockchain_ledger.json` = the model's TEST decisions only. It is the file the professor reviews.**
  - Removed: the COST confirmation blocks (2016–2020), added once by mistake and once more by a notebook re-run before its fix.
  - Then, by the user's choice, the file was **restarted as a COST-only chain** (genesis prev_hash = 0…0): 1,478 `COST-JUDGE-FULL` holdout-test decisions, 2021-01-04 → 2026-11-19. The chain is valid.
  - The 49 old QNT blocks are archived unchanged in `AUDIT_BACKUP_20261121/blockchain_ledger.json`, and every intermediate version is snapshotted in `ledger_snapshots/` through `project_ledger.log_file`.
- **`project_ledger.json` = every change, configuration and step**: 108+ blocks, chain intact. The STEP keys `cost_blockchain_test_only`, `cost_blockchain_fix_readded` and `cost_blockchain_cost_only` document the cleanup.
- The notebook writes only holdout/forward decisions and stops if it finds a non-test COST block. A re-run adds 0 blocks.

## 6i. Final-project notebook rewrite (executed 2026-11-21)
- **Why**: at the user's request, `COST_Research_Pipeline.ipynb` was rewritten as a detailed, production-level final-project notebook. It mirrors the QNT notebook's structure: ledger → data → features → targets/splits → model → tuning → freeze → agents/judge/simulator → portfolio tests → baseline tiers → error analysis → holdout → production layer → notes.
  - **No strategy, configuration or result was changed.**
- **Structure**: 86 cells (38 markdown, 48 code), Parts 0–14, 16 charts. The colour palette was validated for colour-vision deficiency, and every chart is labelled directly and paired with a table.
- **Design**: the notebook implements every step inline (features, purging, MLP, HGB/LR/RF, agents, judge, both simulators) and **proves equivalence** with the production code and the locked artifacts.
  - Executed result: **44/44 integrity checks pass.** These include:
    - bit-identical features; causality on 20 cut dates;
    - Track-B search, confirmation and holdout predictions reproduced exactly;
    - Track-A portfolios reproduced exactly from saved predictions;
    - **a live retrain of the 2021 neural refit**: 5 networks, max |Δp| = 2.9e-8, 100% argmax agreement;
    - the shuffle test reproduced (96%); v2 selection reproduced;
    - ledger validity and the tamper test.
- **New analysis, comparison only, holdout untouched**:
  - Tier 0 (naive rules) and Tier 1 (LR / RF / HGB depth 3) baselines on the **confirmation** window only.
  - Error analysis by year and by ATR regime, with terciles fixed on data before 2016.
  - None of it was used for any selection.
- **Ledgers**: the blockchain still holds the 1,478 test decisions (a re-run adds 0). The project ledger got the `cost_notebook_v2` STEP and FILE versions.

## 6j. Dashboard switched from QNT to COST (2026-11-21)
- `dashboard.py` rewritten for COST (Streamlit + Plotly). Original QNT version archived unchanged: `AUDIT_BACKUP_20261121/dashboard_QNT_original.py` (sha 7c2e3bee…).
- **Read-only**: reads `cost_project/frozen/*`, `cost_project/results/*`, `cost_project/data/*`, `blockchain_ledger.json`, `project_ledger.json` (validated with the project's own `Blockchain.is_valid()`; no add/save). No training, tuning or writes.
- Tabs: Overview · Strategies · Model accuracy (all accuracies in %) · Decisions & ledger (hash-chain re-verified on load) · Live signal · Methodology. Window toggle: final test / confirmation.
- Tested (executed): `streamlit.testing.AppTest` on both windows → 0 exceptions; server returns HTTP 200 on :8501. Visual check in a browser NOT done by me (browser extension not connected).
- `qnt_audit/dashboard_paper.py` (QNT) untouched.

## 6k. Blockchain ledger restricted to the review window Oct–Nov 2026 (user request, 2026-11-21)
- User asked that `blockchain_ledger.json` contain only decisions from 1 Oct to the end of November 2026 (the professor reviews that window). November has 30 days → window 2026-10-01 … 2026-11-30.
- Full 1,478-block test chain archived first, byte-identical: `AUDIT_BACKUP_20261121/blockchain_ledger_COST_full_test_2021_2026.json` (sha 7bb97add…).
- New chain: the 36 existing decision records with datetime in the window (2026-10-01 → 2026-11-19; data end 2026-11-20, whose decision fills at the next open), data fields unchanged, re-indexed from a fresh genesis and re-hashed; validated. Actions: 35 HOLD, 1 SELL. No decision was invented for dates without data (20–30 Nov).
- Notebook §13.4 sync now windowed (portfolio path computed on the full test, then filtered) + new check "only review-window decisions". Dashboard decisions tab: toggle ledger window / full test log.
- Full test results are unaffected (all metrics come from `cost_project/results/`).

## 6l. Review-window test: USD 1M, 2026-10-01 → 2026-11-30 (PRE-REGISTERED before the run, 2026-11-21)
- User: the professor's simulation must start with USD 1M on 1 Oct 2026 and run to the end of November; everything before is training/validation.
- A read-only preview with the *existing* 2026 refit (trained to 2025-12-31) was shown to the user first (A $1.00M never trades, B +14.7%, B&H +19.6%). The user chose the design on stated grounds ("everything before Oct 1 is training/validation"), option "Retrain up to 30 Sep". Caveat recorded: Oct–Nov lies inside the already-evaluated 2021–2026 holdout, so this window is not a fresh untouched holdout for the *configuration choice*; configs were nevertheless selected on 2012–2015 only and are not changed.
- Design: frozen configs A (lb20, dr0.5, L2 0.01, lr 3e-4) and B (HGB depth 2, H=1); ONE refit at B=2026-10-01 with the same walk-forward code (purging by outcome date, purged inner split, train-only scaler/θ/ATR); fresh $1M; same costs/sizing/stops/next-open fills; 200-run shuffle test (default_rng(0)); script `cost_project/cost_octnov.py run`, writes `frozen/OCTNOV_LOCK.json` first and refuses a second run. Outputs `cost_project/results/octnov_*`.
- Data end 2026-11-20 → test currently 2026-10-01 … 2026-11-20 (37 sessions); 23–30 Nov are forward days.
- **Executed** 2026-11-21: `cost_octnov.py run` (lock written first). Refit at 2026-10-01: A 9,877 training rows (last outcome 2026-09-30), B 9,895. Result ($1M cash on 1 Oct → 20 Nov): Track A $1,000,000 (network HOLD on 37/37 sessions, P(BUY) ≤ 30% → judge never bought); Track B $1,147,378 (+14.7%, 9 trades); Buy&Hold $1,196,428 (+19.6%); Donchian/SMA50 $1,171,427. Shuffle: 200/200 ties (no BUY day exists). Nothing changed after seeing it.

## 6m. Headline for the review window = pre-registered v2 selection (user decision, 2026-11-21)
- User observed that a $1M portfolio can only gain if it buys first. Explained: the simulation already starts in cash; HOLD from cash = stay in cash; making Track A "buy first" now would be a post-hoc rule change (look-ahead). User chose (AskUserQuestion) "Feature the v2 strategy": headline = v2 selection Buy&Hold (frozen/config_v2.json, chosen on 2012–2020), Track A/B reported beside it unchanged.
- `cost_octnov.py v2log` (deterministic, simulate_w with target weight 1.0): BUY 1,085.54 shares at the 2026-10-02 open (fees+slip $1,498), then HOLD; $1M → $1,196,427.69; log matches simulate_w exactly. Files: results/octnov_v2_daily_log.csv, octnov_v2_equity.csv, octnov_v2_summary.json.
- `blockchain_ledger.json` rebuilt from that log: 36 blocks 2026-10-01 → 2026-11-19, agent COST-V2-SELECTED, phase review_test_2026-10-01_2026-11-30, Track A probs / Track B P(up) stored as `model_views_info_only`. Previous versions archived in AUDIT_BACKUP_20261121/ (full 2021–26 chain; Oct–Nov slice of the 2021 portfolio; Track-A-cash review version).
- Notebook: new Part 11b (lock/purging checks, exact reproduction of A, B and v2 portfolios, results table, probabilities chart, accuracy in %), executive summary table, ledger sync now from the v2 log with checks (first block = BUY from $1M). Dashboard: new default window "Review test Oct–Nov 2026 ($1M)" with v2 headline.
- Caveat recorded in the notebook: the decision to *feature* v2 was taken after seeing Track A stay in cash; it is defensible only because v2 was selected in advance, and all three results are shown together.

## 6n. Naive momentum baselines (user request, 2026-11-21) — comparison only, NOT pre-registered
- Tested read-only after the review window had been seen, on every window with $1M start, simulate_w, same costs. 1-day: −39.6% / −25.4% / −46.1% / −1.6% (val / conf / final / review). 5-day (C_t > C_{t−5}): −4.7% / +9.5% / +25.3% / +14.9%; buy & hold +117.6% / +166.5% / +208.8% / +19.6%. Accuracy 49–54%, always below "always up".
- Leakage audit (executed, all PASS): exact 5-session definition; truncation test (300 dates); future-poisoning after 2026-10-01; independent next-open execution loop = simulator; outcome after decision; peek-one-day illustration (2021–26 → ~$241M) shows what leakage would look like.
- Added as notebook Part 11c and to the dashboard (all windows, live leakage audit, trade list; colour = validated palette slot 6 #008300). Does not change the headline (v2 Buy & Hold).
- 2026-11-21 (user request): direct end-of-line labels on all line charts (dashboard: portfolio, drawdown, accuracy-by-year; notebook: `plot_lines`), with automatic vertical spacing when lines end close together (checked numerically: ≥ 26 px between labels) and a leader line when a label is moved. Momentum colour = palette slot 6 #008300; it fails CVD all-pairs separation vs orange (ΔE 3.2), so it also carries a secondary encoding (dashed line) as the dataviz rules require. Presentation only; no numbers changed.

## 6o. QNT files consolidated into `QNT_project/` (user request, 2026-11-21)
- Moved (no edits, no deletions) all QNT notebooks, data, docs, `qnt_audit/`, paper-system code, models/bundles, paper ledgers, `audit_results/`, `QNT_BACKUP/`, `Kronos-master/`, `lightning_logs/` into `QNT_project/`; index in `QNT_project/README_QNT_FOLDER.md`. `audit_results` dir was briefly locked; contents moved file by file, empty original dir removed.
- COST dependency: `qnt_core.py` copied byte-identical (sha ae368d7e…) to `cost_project/`; `cost_pipeline.py` line 25 now imports from `cost_project/`; notebook setup cell + builder sys.path updated (stale `qnt_audit` entry removed).
- Executed after the move: cost_pipeline loads qnt_core from cost_project; Track A 2021–26 ($1,823,162), Track A review, v2 review portfolios reproduce exactly; dashboard AppTest 3 windows 0 exceptions. Last full notebook run (before the move): 96 cells, 0 errors, 58/58 checks, ledger 36 blocks / added 0.
- Note: CLAUDE.md still says "read QNT_PROJECT_CONTEXT.md" — now at `QNT_project/QNT_PROJECT_CONTEXT.md`.

## 6p. Dashboard v2 — interactive, strategy/model documentation, model map (user request, 2026-11-23)
- Backup of the previous dashboard: `AUDIT_BACKUP_20261121/dashboard_COST_v1_20261123.py`. Still read-only: no training, tuning or ledger writes.
- New: sidebar starting-capital input (linear scaling, costs proportional), $/% chart units, period slider (KPIs/charts rebased to the sub-period); strategy pills; replay animation; leaderboard; exposure chart.
- New tabs: **Model map** (tree: data → forecasting models → strategies → benchmarks, with accuracy-vs-baseline and return chips, comparison table, accuracy and validation charts); **Strategy guide** (per strategy: role, daily decision steps, parameters from frozen configs, KPIs, position path; Track A architecture/agents/judge/features/refits; Track B features and search; v2 qualification; momentum audit); **Decision inspector** (one decision at a time: probabilities, judge action and reason, positions of all strategies, realised outcome, price context); ledger tab adds per-block verification bar, search, in-memory tamper demo; live-signal gauge; methodology timeline and glossary.
- Position paths for Donchian / SMA50 / momentum / Track B target weights are recomputed live from prices with the pipeline's own formulas (display only).
- Correction found while documenting: Track A uses **47** features (`len(q.ALL_FEATURES)`); the notebook's "61 features" is the union of Track A and Track B columns (47 + 19 − 5 shared) and is correct. `NEW_ASSET_KIT/PLAYBOOK.md` wrongly said 61 for Track A — fixed.
- Executed: AppTest on all 3 windows, 0 exceptions; interactions tested (every strategy in the guide, Track B view, inspector buttons, capital 2M, strategy selection, replay toggle, sub-period, % units). Review tree values match result files (B&H +19.6%, Track B +14.7%, Track A 0.0%).

## 6q. Notebook Part 11d (model & strategy map) + forward update to 2026-11-23 (user requests, 2026-11-23)
- **Part 11d** (builder `cost_project/build_notebook.py`; backups `AUDIT_BACKUP_20261121/build_notebook_before_11d.py`, `COST_Research_Pipeline_before_11d.ipynb`): accuracy table for every forecasting component × window (confirmation / final test / review) vs its naive baseline; strategy table (final test + review); tree figure (data → models → strategies → benchmarks); accuracy-vs-baseline chart. Nothing estimated anew: values recomputed from the reproduced predictions/portfolios and `check()`-ed against Parts 9/11/11b and the frozen configs. Reading text written from the executed numbers (first draft wrongly said Track B "follows the trend"; it lost −20.2% on the final test — corrected before saving).
- **Forward update** `cost_project/cost_forward.py` [executed]: fetched sessions after the frozen data end into `cost_project/data/forward/2026-11-23/` (frozen data, locks and octnov_* files untouched). Yahoo re-rounds old dividend-adjusted prices on every download (max 1.4e-6 relative, all before 2026-07-22); accepted only with rel < 1e-5 overall and the last 60 sessions bit-identical; frozen rows kept as-is, only the new session appended. Re-created the 2026-10-01 refit: same training rows, Track A max prob. diff 2.8e-8, Track B 0 vs the locked run. Results: `results/forward_2026-11-23_summary.json`, `_signals.csv`.
- **Signal at the close of 2026-11-23** [executed, PROVISIONAL bar — fetched the same day; the close moved from 1,099.52 to 1,097.91 between two fetches]: v2 Buy & Hold HOLD, marked value $1,191,825 (+19.2%); Track A judge HOLD (P S/H/B 24.4/50.8/24.7%, in cash); Track B P(up) 54.8% → weight 1.0; 5-day momentum CASH (−1.42%). A same-day bar is flagged `provisional`; a later run archives that folder (`<date>_provisional_<time>`) instead of overwriting.
- **Ledger not written.** The v2 decision of 2026-11-20 (HOLD, filled 2026-11-23 open) is listed as "not yet in blockchain_ledger.json" pending the user's decision.
- Notebook now 104 cells (13.3b shows the forward update); full run 0 errors, **63/63 checks**, blockchain 36 blocks (added 0). Dashboard live tab reads the newest forward summary; AppTest 3 windows 0 exceptions.

## 6r. Course-methodology compliance: Track C (LSTM/GRU + 4 agents), net-profit statement, 17 rule strategies (user requests, 2026-11-24)
- **Audit against the professor's brief** [static inspection]. Met before: chronological splits, costs, next-open execution, agents, blockchain fields, B&H + technical baselines, dashboard. Gaps: (1) no LSTM/GRU return forecaster (Track A = MLP classifier, Track B = HGB); (2) no MAE/RMSE; (3) the four agents (forecast/strategy/risk/execution) not explicit; (4) no "net profit = V_T − V_0 − costs" statement with win rate for every strategy. Asset deviation (COST instead of XAU/USD) was approved by the professor.
- **Disclosure:** everything in this section was designed AFTER the A/B/v2 final test had been opened (2026-11-21) and the review results seen. Settings use pre-2016 data only and were frozen before each test ran; the headline stays the pre-registered v2 selection.
- **Track C** `cost_project/cost_trackc.py` [executed]. Validation search 2012–15 (8 configs × 3 seeds): selected **LSTM, 32 units, lookback 20**, τ = 0.05% (validation RMSE 1.0180% vs 1.0215% zero forecast). `frozen/config_C.json` then `frozen/TRACKC_LOCK.json`. Out of sample: RMSE 1.2467% vs 1.2418% zero (2016–20), **1.3948% vs 1.3956%** (2021–26); MAE worse than zero on both; directional acc. 49.6% vs 53.5% always-up; IC 0.006 → no forecasting skill. Portfolio (USD 1M, costs): confirmation +74.5% (B&H +166.5%); **final test +90.2%, Sharpe 0.69, DD −20.6%** (B&H +208.8%, 0.98, −31.4%); max-loss rule fired once; review window = B&H (+19.6%, stayed long). Agent engine equals `simulate_w` on the same weights; round-trip P&L sums to equity P&L. Log: `cost_project/results_trackc_log.txt`.
- **17 rule strategies from `Strategies.jpeg`** `cost_project/cost_rules.py` [executed]. Params by max net Sharpe 2000–15; qualification on 2016–20 (net profit > 0, Sharpe ≥ B&H, shallower DD) → **none qualified** (B&H 2016–20 Sharpe 1.03). `frozen/config_rules.json`, then `frozen/RULES_LOCK.json`. Final test (all reported): 12/17 profitable, **none beat B&H +208.8%**; best MACD zero cross +117.7% (Sharpe 1.10 > B&H 0.98, DD −15.5%) — NOT adopted: failed qualification (2016–20 Sharpe 0.27), picking it now = selection on the holdout. All indicators pass a truncation (causality) test. bb_rsi_combo with RSI<50 is identical to bb_reversion (RSI is always < 50 below the lower band) — reported as is.
- **Notebook** (backups `AUDIT_BACKUP_20261121/build_notebook_before_11e.py`, `COST_Research_Pipeline_before_11e.ipynb`): new 0.6 compliance map, 11e Track C (incl. live reproduction of the review refit), 11f net-profit statement for every strategy (identity gross − costs = V_T − V_0 checked), 11g rule strategies; executive summary and TOC updated.
- **Samsung kit**: `C:\Users\hp\S7\SAMSUNG_005930\` created (CLAUDE.md, PLAYBOOK.md, COURSE_BRIEF.md, START_PROMPT.md, project_ledger.py, reference/ templates). `NEW_ASSET_KIT/PLAYBOOK.md` updated with Track C / rule strategies / net-profit / compliance map phases.

## 6s. Review window = the strategy test window: every strategy, 1 Oct 2026 → latest session (user request, 2026-11-24)
- User clarification: strategies are tested on **1 Oct → 30 Nov 2026 from USD 1M cash**, not on the whole history. Part 11g (long-history test) is kept as supporting evidence; **Part 11h** is the review-window comparison.
- `cost_forward.py` [executed] now (a) excludes today's bar before 22:00 UTC (the session is incomplete), (b) evaluates every strategy on the review window with frozen settings: headline v2, Tracks A/B/C, Donchian, SMA50, 5-day momentum, and the 17 rule strategies (params from 2000–15); indicators use pre-October history only as warm-up. Each curve is checked to be identical to the locked review run on common dates (Track C forecast diff 4.9e-11). Outputs `results/forward_2026-11-23_review_equity.csv`, `_review_positions.csv`, and the `review_window_all_strategies` field of the summary. Backup `AUDIT_BACKUP_20261121/cost_forward_before_review_all.py`.
- Data: 23 Nov bar re-fetched on 24 Nov → final (close unchanged at 1,097.91); provisional copy archived as `data/forward/2026-11-23_provisional_2026-11-23T183912/`.
- Results to 23 Nov [executed]: headline +19.18% ($1,191,825) = Track C = ATR breakout (best); Donchian / SMA50 / BB-bandwidth +16.69%; Track B +14.30%; MACD +13.68%; momentum +13.43%; VWMA +11.35%; regression slope +10.79%; EMA / SMA200 / volume-trend +10.00%; Ichimoku +9.64%; %B +1.83%; 6 mean-reversion rules and Track A 0.0% (never traded); pivot bounce −2.65%. Nothing beat the headline.
- Notebook: Part 11h added (backups `build_notebook_before_11h.py`, `COST_Research_Pipeline_before_11h.ipynb`); full run 122 cells, 0 errors, **84/84 checks**. Ledger not written (blockchain still 36 blocks).

## 6t. Dashboard: "🏁 Strategy arena (Oct–Nov)" tab (user request, 2026-11-24)
- New second tab in `dashboard.py` (backup `AUDIT_BACKUP_20261121/dashboard_before_arena.py`); reads the newest `forward_*_summary.json` + `_review_equity.csv` + `_review_positions.csv` (read-only, nothing recomputed or tuned): integrity pills (identical to the locked run, latest bar final/provisional), KPIs (headline value, best other strategy, number beating / tying the headline, never traded, lost money), filterable/sortable leaderboard of all 24 strategies (scaled by the sidebar capital), portfolio-path chart with strategy picker and direct end labels, invested/cash heatmap per strategy, and expanders for Track C (forecast MAE/RMSE vs zero, final-test curve, the four agents) and the 17 rules on the long history (qualification + final test).
- `cost_forward.py` now also writes Track A's daily position (it was missing from the positions file); re-run [executed], checks unchanged.
- AppTest [executed]: 3 windows + arena interactions (sort, family filter, strategy picker) + return-units mode → 0 exceptions.

## 6u. Autonomous paper-decision ledger + dividend fix (user request, 2026-11-25)
- **User decisions** (2026-11-25):
  - Log the headline v2 decision automatically every session, with no manual step.
  - Backfill the decisions of 11-20, 11-23 and 11-24.
  - Block style is commit + fill.
  - Anchor each run by git commit + push to a new private GitHub repo covering the whole project.
  - Logging must **continue after 2026-11-30 until the presentation day**, with no end date. The Oct–Nov file is the one sent to the professor.
- **`cost_project/auto_ledger.py`** (new). `run` calls `cost_forward.main()`, then: sync, auto snapshot, receipt line in `ledger_receipts.txt`, git commit/push.
  - Block types:
    - `DECISION` is written at the close of day t, and only if it is still before the next open; otherwise it is refused.
    - `FILL` carries the next-open price, the next-close value and `decision_block_hash`.
    - `DECISION+FILL` with `late_entry: true` covers backfills and missed nights.
  - Phases: decisions ≤ 2026-11-30 get `review_test_2026-10-01_2026-11-30`; later ones get `forward_live_paper_2026-12-01_onward`, with a paper-only note.
  - Once the 11-30 FILL exists, `blockchain_ledger_SUBMITTED_2026-10-01_2026-11-30.json` (+ `.sha256`) is written automatically, holding the review-phase prefix of the chain.
  - Safety: the chain is verified before and after each write; a timestamped backup goes to `ledger_backups/auto/`; the write is atomic; existing blocks are never modified; a run stops if the chain value does not continue (relative tolerance 1e-6); a lock file prevents overlapping runs.
- **Dividend fix in `cost_forward.py`** (backup `AUDIT_BACKUP_20261121/cost_forward_before_dividend_rescale.py`).
  - Cause [executed]: COST paid a **USD 30 special dividend, ex-date 2026-11-24**, and Yahoo rescaled the whole adjusted history by a constant 0.97267539 (relative std 2.2e-8). The original guard stopped the run.
  - Fix: if new/old is the same constant for every price column and every overlapping session, divide the download by that factor so new bars sit on the frozen total-return scale; otherwise stop as before. Frozen rows are unchanged, and the factor is recorded in `data_report.json`.
  - Refit reproduction after the fix: Track A 2.8e-8, Track B 0, same training rows.
- **Executed today.**
  - The first run (13:21Z) failed on the dividend, but the sync still backfilled 11-20 from the 11-23 data.
  - The second run (13:22–13:28Z) stopped on a 4-cent continuity difference, caused by rescale rounding; tolerance changed from $0.01 to 1e-6 relative.
  - `sync` at 13:28:35Z added 11-23 `DECISION+FILL` (late; value $1,218,386.53, which includes the dividend) and the **11-24 `DECISION` before the 11-25 open** (14:30Z).
  - Chain valid, 39 blocks.
- **Tests run** [executed]: `cost_project/tests/test_auto_ledger.py`, run on a temporary copy of the 36-block backup, passed. It covers DECISION→FILL linkage, the stale-data refusal, idempotent re-sync, tamper detection and refusal of a chain-value jump.
- **Other edits:**
  - Dashboard ledger table: one row per decision, so a DECISION row is hidden once its FILL exists (backup `dashboard_before_autoledger.py`).
  - Notebook builder: the "only Oct–Nov" check is replaced by review-phase / forward-phase checks plus a "review blocks are a chain prefix" check (backup `build_notebook_before_autoledger.py`). The notebook has **not** been re-executed.
- **Scheduler:** Windows task "COST auto ledger", weekdays 23:30 Morocco time = 22:30 UTC, runs `cost_project/run_auto_ledger.cmd`. The run-when-available / wake settings could not be applied from this session.
- **Known risks:**
  - The PC must be on; a missed night becomes a late entry.
  - Yahoo outages.
  - A stock split would still stop the run, by design.
  - US holidays are harmless (no new bar means nothing is written).
- **Health check** (added 2026-11-25, user request "everything automatic"): `auto_ledger.py health`, run by the task "COST auto ledger health" daily at 09:00 and 5 minutes after logon (run-when-available, wake, battery). It re-runs a missed night, commits and pushes, and checks that the GitHub ledger is byte-identical to the local one. On remaining problems it sends a Windows toast and opens one GitHub issue per day. Hard-coded NYSE holiday list for 2026–27. [executed]:
  - `health` → OK.
  - Run through Task Scheduler → Last Result 0, OK.
  - `test-alert` → GitHub issue #1 created, then closed.
  - The calendar returns the right last session on 6 dates (Thanksgiving, weekend, Christmas).
- GitHub repo `Habibskizo/COST-prediction-bot` (private) created and pushed 2026-11-25. `.gitattributes` `* -text`, so files are byte-identical; checked by SHA-256.

## 6v. Cloud writer (GitHub Actions) + PC clock correction (2026-11-25)
- **Cloud check 1** [executed, run 45639797884]: Track A did not reproduce on the Linux runner (max prob. diff **0.049** vs 1e-5); retraining differs across platforms. Track B was exact. The safety check stopped and nothing was written.
- **Fix: frozen refit bundle** `cost_project/refit_bundle.py`, `frozen/forward_refit_2026-10-01/` (10 `.keras` files + MANIFEST with SHA-256 checksums).
  - Trained once on the research PC by `cost_forward.py --save-bundle`; the manifest is written only after every reproduction check passed (A 2.8e-8, B 0, C 4.9e-11, rules / C / headline curves identical).
  - Every forward run now **loads** these weights: identical numbers, 18 s instead of about 9 min.
  - The scaler, purging and targets are recomputed exactly as before. No parameter is chosen.
- **Dividend-rescale noise** [executed]: re-downloads after the rescale differ by about 5e-8 relative. When the bar was rescaled and the difference is below 1e-6, the saved forward file is kept; anything larger still stops.
- **Cloud check 2** [executed, run 45641298867]: Track A **1.3e-7**, Track B 0, all Track C / rules / headline checks pass, 0 blocks to add.
- **Switch:** `cost_project/LEDGER_WRITER` = `cloud` (commit 890c630).
  - The workflow `.github/workflows/auto-ledger.yml` (weekdays 22:30 UTC) writes, commits and pushes.
  - The PC tasks are now **mirror only**: `git pull --ff-only` plus verification. They write untracked `auto_ledger_local_log.txt` / `health_status_local.json` and alert if the cloud is more than 6 h late.
  - Cloud write test [executed, run 45641733022]: commit bdcd860 pushed. PC mirror test, direct and via Task Scheduler: MIRROR OK, result 0.
- **CORRECTION: PC clock about 61 min slow** [executed: local `date -u` 14:09:45 vs GitHub/Google HTTP Date 15:10:28–33 GMT; Windows zone "Morocco Standard Time" with bias 0].
  - Every `logged_at_utc` / log timestamp written by the PC on 2026-11-25 is about 61 min early.
  - **Block 38** (2026-11-24 DECISION) says `13:28:35Z`; the true time was about **14:29:18 UTC**. That is still before the 2026-11-25 open (14:30 UTC), but by about 40 s, not about 1 h.
  - Blocks 36–37 (late entries) are affected the same way.
  - Blocks are not edited (that would break the chain). From 2026-11-25 22:30 UTC all blocks are written by GitHub Actions, whose clock is NTP-synced.

## 6w. Investment window ends at the 30 Nov close + dashboard follows the ledger (user requests, 2026-11-25)
- **User rule:** the investment runs 1 Oct → 30 Nov 2026. Buy & hold is held **without interruption** and the investor's result is the value at the **30 Nov close**; nothing is sold early.
- **Problem found:** the old code closed the review window with the FILL of the 30 Nov decision. That FILL is valued at the 1 Dec close, so the "review result" would have included a December session. The all-strategy comparison in `cost_forward.py` was also open-ended, running to the newest session.
- **Fix** (backups `AUDIT_BACKUP_20261121/auto_ledger_before_review_end.py`, `cost_forward_before_review_end.py`):
  - `auto_ledger.py`: decisions **before** 30 Nov are review phase. The decision at the 30 Nov close executes on 1 Dec, so it is forward phase.
    - A one-off **`REVIEW_END`** block (datetime 2026-11-30, review phase) is written right after the FILL that ends at the 30 Nov close. Its contents:
      - final value = units × 30 Nov close, which must equal that FILL's portfolio_after; otherwise the job stops;
      - net profit, return, and the entry costs taken from the locked v2 summary ($1,498.25);
      - "position NOT sold", the dividend note, and the exit cost if sold (info only).
    - The professor's snapshot `blockchain_ledger_SUBMITTED_2026-10-01_2026-11-30.json` is written as soon as REVIEW_END exists, which is the 30 Nov night run. It ends with REVIEW_END.
    - Health checks ignore REVIEW_END when they find the latest decision (`last_decision`).
  - `cost_forward.py review_all`: once the data reaches 30 Nov, decisions are cut before 30 Nov. Equity at the 30 Nov close depends only on decisions up to 27 Nov, because fills happen at the next open. So every strategy ends at the 30 Nov close.
    - A guard stops the job if any curve ends elsewhere. While building it, the guard caught a Track B alignment bug: the weight series was aligned on the full pB index. Fixed.
    - The summary gains a `review_window` field (start, end, complete, valued_at, note).
- **Dashboard** (`dashboard.py`, backup `dashboard_before_forward_extend.py`), still read-only:
  - The review window now adds the sessions after the locked data end (2026-11-20) from the newest forward update. These are appended only if the forward curves equal the locked run on common dates (rtol 1e-9). It is capped at the 30 Nov close.
  - Prices are extended the same way (last 60 common sessions must agree, rtol 1e-6).
  - The v2 decision log is extended from `blockchain_ledger.json`.
  - Loader caches expire after 5 minutes, so nightly pulls show without a restart.
  - The Overview shows "window running" or "window closed: final value".
- **Dashboard follows every ledger write:** `cost_project/tests/dashboard_smoke.py` loads the dashboard headless (AppTest, 3 windows) and checks three things:
  - no exception;
  - the review window reaches min(newest data end, 30 Nov);
  - the sidebar shows "VALID · N blocks" for the current ledger.
  - The GitHub workflow runs it after every write (and in check runs), so a failure fails the run and GitHub e-mails the owner. `requirements-ledger.txt` gains streamlit 1.58.0 and plotly 6.7.0.
- **Tests executed:**
  - `tests/test_review_end.py`: window shortened to 23 Nov on real data, temp copy of the ledger.
    - Blocks produced: 11-20 late review, REVIEW_END = 23 Nov FILL value ($1,191,824.97), 11-23 forward.
    - Sync is idempotent, the snapshot ends with REVIEW_END and is written once, and the real ledger is untouched.
  - `tests/test_auto_ledger.py`: pass.
  - `cost_forward.main()` sandbox with the window end set to 23 Nov: every curve ends 23 Nov, headline $1,191,824.97. Files were restored byte-for-byte.
  - A real `cost_forward.py` run today reproduced `forward_2026-11-24_*` exactly (final values diff 0.0, equity identical).
  - Dashboard smoke test: OK (39 blocks, to 2026-11-24, 0 exceptions).

## 6x. Notebook re-run to the 25 Nov close + presentation refresh (user request, 2026-11-27)
- Request: bring the notebook, dashboard and deck up to the latest session. 26 Nov 2026 = Thanksgiving (NYSE closed); 27 Nov session was still open at run time (14:07 UTC per GitHub Date header), so the latest complete close is **25 Nov**. `forward_2026-11-25_*` (written 26 Nov 04:16, not provisional) already existed; no new fetch, no parameter changed.
- Backups: `AUDIT_BACKUP_20261121/COST_Research_Pipeline_before_rerun_20261127.ipynb` (sha 1fda8a8e…), `project_ledger_before_rerun_20261127.json`.
- **Executed:** `nbconvert --execute` of `COST_Research_Pipeline.ipynb` top to bottom (fresh kernel) → 84/84 checks PASS, 0 cell errors; then the executed copy replaced the notebook.
  - §11h / §13.3b now read data to 2026-11-25: headline v2 Buy & Hold $1,212,918.06 (+21.29%); Track C and ATR breakout tie; Track B $1,163,192 (+16.32%); Track A $1,000,000 (never bought).
  - `blockchain_ledger.json` untouched (sha 80881d12… before and after; §13.4 "added 0, already present 36"). Cloud stays the only writer.
  - `project_ledger.json` appended by §13.5 as designed (notebook + AUDIT_NOTES file log; snapshots in `ledger_snapshots/`).
  - Known display quirk (not changed): §13.3b prints the 20/23/24 Nov headline decisions as "not yet in blockchain_ledger.json" although they are there as DECISION/FILL blocks (the cell matches only the legacy block format). §13.4 "41 decisions" counts blocks.
- Dashboard: no code change. `tests/dashboard_smoke.py` → OK, ledger 41 blocks VALID, review window to 2026-11-25 (includes the 25 Nov DECISION).
- Deck (Slides artifact): review/ledger screenshots re-taken from the re-run; review, summary and cover figures updated to the 25 Nov close.

## 6y. Automatic refresh after each pulled cloud commit (user request, 2026-11-27)
- `cost_project/auto_refresh.py`:
  - Runs `git pull --ff-only`. It acts only if the newest forward run or the ledger tip changed; the last seen state is in `auto_refresh_state.json`.
  - It then executes the notebook into `COST_Research_Pipeline.autorun.ipynb`. The copy replaces the notebook only with 0 cell errors, 0 FAIL lines and "N / N checks passed" complete; one rolling backup is kept in `AUDIT_BACKUP_20261121/`.
  - Guard: blockchain_ledger.json must be byte-identical after the run, otherwise it is restored with `git checkout` and an alert is raised.
  - Afterwards it rebuilds the deck, runs `tests/dashboard_smoke.py`, and shows a toast.
  - It never commits or pushes.
- `cost_project/presentation/build_deck.py`:
  - It uses the 13 slides of the online deck as HTML templates with `{{FIELDS}}`, filled from the newest `forward_*_summary.json` and the ledger.
  - It re-takes two screenshots: §11h.2 (review chart) and §13.4 (ledger). The four final-test images are fixed.
  - It renders each slide with headless Chrome and writes `COST_Prediction_Bot.pptx` with speaker notes, using python-pptx 1.0.2, which was installed.
- The online Slides artifact is not updated automatically: headless `claude -p` has no Artifact tool (tested).
- **Executed:** full forced end-to-end run of the job via pythonw. Result:
  - 84/84 checks, 8.2 min;
  - deck rebuilt;
  - DASHBOARD OK, 41 blocks;
  - blockchain_ledger.json sha 80881d12… unchanged.
- Triggers installed 2026-11-27 at the user's request: task "COST auto refresh" (hourly + logon, first run 16:05 local) and .git/hooks/post-merge.

## 6z. Half-day false "provisional" flag fixed (user approval, 2026-11-28)
- Symptom:
  - The 27 Nov 2026 bar (NYSE early close) was flagged provisional by the S&P low-volume test, although it was fetched the next day (04:04 UTC).
  - The notebook check "latest bar is final" failed, so auto-refresh kept the old notebook and deck (3 failed runs, alerts).
- Fix, commit 772c017 (`cost_forward.py`):
  - New `NYSE_EARLY_CLOSES` = {2026-11-27, 2026-12-24, 2027-11-26}.
  - On those days the low-volume test is ignored; the same-day test still applies. The report gains `half_day_session`.
- `auto_refresh.py`: the same failing data is retried at most once per UTC day.
- **Executed:**
  - `tests/test_auto_ledger.py` and `tests/test_review_end.py`: PASS (real ledger untouched).
  - Cloud run 46157347647 (manual, mode=run):
    - 27 Nov re-fetched as a final bar; the provisional copy was archived as `data/forward/2026-11-27_provisional_2026-11-28T040434/`;
    - 0 blocks added (43); DASHBOARD OK.
  - Local auto-refresh after the pull: 84/84 checks, deck rebuilt, review window to the 27 Nov close: $1,225,194 (+22.5%), Track B +17.5%, 43 blocks.
- Unchanged by design: blocks #41 (FILL 25 Nov) and #42 (DECISION 27 Nov) keep `bar_status: provisional`, as written on 28 Nov 04:04 UTC (immutable hash chain).

## 2026-11-29 · Portability test for the professor's machine (executed, on copies only)
Copies of the working tree (all 503 tracked and untracked, non-ignored files) were made in a temporary folder whose path has spaces. The original files were not modified.
- **Test A** (same Anaconda env: Python 3.14.6, TF 2.22.0rc0, different folder path): notebook executed end to end with nbconvert in 834 s. Integrity checks: 84 PASS, 0 FAIL, no errors. `dashboard_smoke.py` passed (3 windows, 0 exceptions, ledger 43 blocks VALID).
- **Test B** (fresh uv venv, Python 3.12.13, `requirements-ledger.txt` + matplotlib, nbconvert, ipykernel): installed cleanly, then the notebook executed in 616 s. Integrity checks: 84 PASS, 0 FAIL, no errors. Dashboard smoke test passed. Neural re-run margins: 2021 refit max |Δp| 2.87e-08 (tolerance 1e-3), forward refit 1.3e-07 (tolerance 1e-5), Track C 4.9e-11 (tolerance 1e-6).
- **Finding confirmed:** executing the notebook appends FILE blocks to `project_ledger.json`, 15 of them in Test A, each with the runner's absolute path (cell 67). `blockchain_ledger.json` and the notebook were unchanged. A professor who re-runs the notebook would therefore modify the submitted project ledger.
- **Not tested:** a different CPU or OS for the notebook (the dashboard is tested daily on a Linux CI runner); TensorFlow versions other than 2.22.0rc0; Python 3.10 or older (the pinned numpy and pandas need Python 3.11 or newer).

## 2026-11-29 · Dashboard shadow and interaction polish (display only)
- Backup: `AUDIT_BACKUP_20261121/dashboard_before_shadows_20261129.py`.
- Change: CSS only, in the `<style>` block of `dashboard.py`. Adds shadow-level tokens (`--e1`, `--e2`, `--e3`, inset `--e-in`) tinted from the warm ink colour, plus a focus ring, an ease-out curve and a 180 ms duration. They are applied to: header; KPI, card and tree nodes; flow boxes; status pills; buttons (hover lift, press-in, keyboard focus ring, disabled); strategy pills and the Value/Return switch (active state tinted blue); tabs; input fields (inset, with a ring on focus); slider handles; chart, table, expander and alert containers; the sidebar edge; text selection colour and scrollbars. When the operating system asks for reduced motion, the movement and transitions are switched off.
- No data, logic, numbers or copy changed.
- Tests: `cost_project/tests/dashboard_smoke.py` executed → DASHBOARD OK (3 windows, 0 exceptions). Design detector: 2 warnings, both in styling that predates this change and was left alone (4px coloured left edge on KPI and tree cards; Inter font).
- Not verified: visual rendering in a browser (Chrome extension not connected).

## 2026-11-29 · Portability fixes (executed)
Backups in `AUDIT_BACKUP_20261121/*_before_portability_20261129.*` (notebook, build_notebook.py, auto_refresh.py, requirements.txt, README.md).
Changes, made identically in `COST_Research_Pipeline.ipynb` and `cost_project/build_notebook.py`:
1. **Read-only by default.** Cell 0 defines `LOG_PROJECT_LEDGER` (env `COST_LOG_PROJECT_LEDGER=1`) and `SYNC_DECISION_LEDGER` (env `COST_SYNC_DECISION_LEDGER=1`), both OFF by default.
   - Part 13.4 (decision chain) writes `blockchain_ledger.json` only when switched on. Otherwise it reports how many review blocks are missing.
   - Part 13.5 logs to `project_ledger.json` only when switched on. Otherwise it only verifies.
   - No check was removed or loosened.
2. **`auto_refresh.py`** passes `COST_LOG_PROJECT_LEDGER=1` to its notebook run, so this PC keeps logging file versions as before. The decision chain stays off (mirror mode, unchanged).
3. **Ledger cell synced from the builder.** Cell 116 was already out of sync before this change: the notebook still had the older check "blockchain contains only review-window decisions (Oct–Nov 2026)". That check would FAIL, and stop the notebook, as soon as the cloud writer appends the first `forward_live_paper` block on 2026-12-01. The builder's version (review blocks in the window, forward blocks after it, review blocks a prefix of the chain) is now in the notebook. Checks: 84 → 86.
4. `build_notebook.py` now writes next to the project folder instead of to a hard-coded `C:\Users\hp\...` path. One `json.load(open(BC))` now has an explicit `encoding="utf-8"`.
5. `requirements.txt` is fully pinned (Python ≥ 3.11), adding matplotlib, plotly, notebook, nbconvert and ipykernel. `requirements-ledger.txt` (CI) is unchanged.
6. `README.md` has a "How to run" section.

**Test C** (fresh copy of the 509 working-tree files, new uv venv on Python 3.12.13 built only from the new `requirements.txt`; install took 26 s): the notebook executed with no ledger env vars in 515 s, **86/86 PASS, 0 FAIL**. The dashboard smoke test passed. A SHA-256 comparison of every file in the copy before and after the run: **no file changed**.
Holdout: untouched. No result, config, threshold or model was changed. The notebook re-runs the frozen pipeline only.
- **Real notebook refreshed** (executed, read-only mode, Anaconda Python 3.14.6, in the project folder) so the saved outputs match the new code: 531 s, **86/86 PASS**, no errors. `blockchain_ledger.json` and `project_ledger.json` are byte-identical before and after. Pre-refresh copy: `AUDIT_BACKUP_20261121/COST_Research_Pipeline_before_portability_20261129.ipynb`.

# 7. Track C becomes the decision-making strategy (user decision, 2026-12-01)
- **User decision (2026-12-01):** "archive all the decisions of the buy and hold in the blockchain and replace that with Track C"; "Track C is the main strategy from 1 Oct until I present the project".
- **Disclosure (post-hoc):** this choice was made AFTER the Oct–Nov review results and the 2021–26 final-test results were known. It is not pre-registered. The pre-registered v2 rule selected Buy & Hold (§6d/6e), and that record is archived, not rewritten.
  - Track C itself is unchanged: frozen config (validation 2012–15, `frozen/config_C.json`), the single 2026-10-01 refit (LSTM weights loaded from `frozen/forward_refit_2026-10-01/`), fixed agent rules. Nothing was refit, tuned or chosen.
  - In the review window Track C bought at the 2 Oct open and never sold, so its USD result equals Buy & Hold's: **$1,205,016.45 (+20.50%)**. The switch does not change the reported review number.
  - Track C showed no forecasting skill in testing (§6r: RMSE ≈ zero forecast, direction 49.6% vs always-up 53.5% in 2021–26). This must be stated wherever Track C is presented as the main strategy.
- **What changes (code):**
  - `cost_trackc.review_window(d, cfg, end=None)`: optional prediction end; the default is unchanged. `run_agents` also returns its end state (cash, units, peak, cooldown) in the stats dict; no change to its decisions.
  - `cost_forward.trackc_forward()`: ONE continuous Track C portfolio from the 2026-10-01 decision to the newest close plus the pending decision, written to `results/forward_<end>_trackC_events.csv` and `summary["trackC_live"]`. It stops unless the forecasts reproduce the locked review run (< 1e-6) and the equity equals the review-window Track C curve (rtol 1e-9).
  - `auto_ledger.py`: agent `COST-C-LSTM`. One-off `migrate`: the v2 chain (46 blocks, sha 6f130453…, tip f0f41c8d…) is copied byte-identical to `ledger_archive/v2_buyhold/blockchain_ledger.json` (+ .sha256); the submitted v2 snapshot (sha 818df294…) is moved unchanged to the same folder; the new chain starts with a `CHAIN_START` block that records the archive hashes and the disclosure. Then Oct–Nov Track C decisions are logged as `DECISION+FILL` with `late_entry: true`, `REVIEW_END` at the 30 Nov close, and from 30 Nov on DECISION/FILL in the forward phase. Each DECISION carries `track_c` (forecast mu/sd, seed agreement, strategy signal, risk weight and reason); Track A/B views stay info-only. A new `blockchain_ledger_SUBMITTED_2026-10-01_2026-11-30.json` (Track C) is written automatically.
  - The migration and all writes happen in the GitHub Actions run (cloud stays the only writer).
  - Tests: new `tests/test_trackc_ledger.py`. The old v2 tests moved unchanged to `tests/archive_v2_buyhold/`.
- **Executed (sandbox clone in the scratchpad; real ledger untouched):**
  - `trackc_forward` on the 2026-11-30 forward data: 36/36 locked Track C events reproduced (max portfolio diff 0.0, same actions). Pending 30 Nov decision: HOLD (mu +0.069%, 60% seeds up, target weight 1.0).
  - `auto_ledger.py sync`: migration + 42 blocks (41 late DECISION+FILL, REVIEW_END $1,205,016.45); chain valid (43 blocks); second sync adds 0; new SUBMITTED snapshot written. The 30 Nov DECISION was correctly refused at 20:32 UTC (the 1 Dec open had passed); it becomes a late DECISION+FILL once the 1 Dec bar exists.
  - `tests/test_trackc_ledger.py`: 8/8 pass (migration byte-identical + idempotent, late entries + on-time DECISION, FILL linkage, stale-decision refusal, REVIEW_END + forward DECISION, sync idempotent, tamper detection, value-jump refusal, wrong-chain refusal).
  - `tests/dashboard_smoke.py` on the sandbox Track C chain: DASHBOARD OK (3 windows, 0 exceptions, 43 blocks VALID).
- **Not changed (user said "stop dashboard"):** `dashboard.py` still labels Buy & Hold as the headline, and its decision log extension reads only the archived agent id. The notebook (§13.4) and the presentation deck still describe v2 Buy & Hold as the headline. These need a follow-up before presenting.
- **Known cosmetic issue (pre-existing):** the locked `results/C_octnov_events.csv` labels its agent `COST-C-GRU` although `config_C.json` says LSTM; the forward run uses the config (`COST-C-LSTM`). Not changed (locked file).
- **Follow-up, same day (user requests "update the dashboard and notebook for track c", "also update the presentation"):**
  - `dashboard.py` (commit 7ba6e49): Track C is shown as the main strategy (Overview, arena, model map, guide, inspector, ledger tab with the CHAIN_START disclosure, live signal with the four agents' pending decision); buy & hold is the pre-registered benchmark. [executed] smoke test OK on both the v2 chain (46 blocks) and the sandbox Track C chain (43 blocks).
  - `build_notebook.py`: executive summary and conclusions name Track C as the main strategy with the post-hoc disclosure; §13.3b shows the Track C pending decision and checks the forward Track C portfolio against the notebook's re-run; §13.4 verifies CHAIN_START, the archived v2 chain hashes, every Track C block against the notebook's re-run of the agents, and REVIEW_END (old v2 checks kept for an unswitched chain); §11h.2 draws Track C first. **Bug fixed:** the check "forward blocks dated after the review window" failed on the correct 30 Nov forward DECISION (decided at the 30 Nov close, filled 1 Dec); it is now ">= 30 Nov". [executed] sandbox run with the Track C chain: **89/89 checks PASS**, 0 cell errors.
  - Presentation sources (`presentation/build_deck.py`, slides review/summary/limits/ledger/cover/demo/architecture): Track C = main strategy, disclosure on the summary, limits and ledger slides. Backup `AUDIT_BACKUP_20261121/deck_before_trackc_20261201/`. The .pptx is rebuilt after the real ledger switch (needs the re-executed notebook). The online Slides artifact was not updated (artifact service unreachable in this session).
- **2026-12-03 — Track C keeps paper-trading after 30 Nov, autonomously (user request):**
  - Found: the 1 Dec scheduled run started 19 h late (2 Dec 17:41 UTC), the 2 Dec run never started, and a catch-up run (47166508594) STOPPED with the ledger unchanged: "no model view for 2026-12-01". Cause: the info-only Track A/B predictions were capped at the review window end (`cost_octnov.E_EXCL`).
  - Fix (commit after 51b402c): `run_A_window`/`run_B_window` take an optional `end`; `cost_forward.py` predicts to the newest session with the same frozen refit and uses the extended rows only for the signals file; simulations and the review table still use the window rows. Backups `AUDIT_BACKUP_20261121/cost_{octnov,forward}_before_forward_views_20261203.py`.
  - Workflow: backup cron triggers at 23:45, 02:15, 05:15, 09:15 UTC (idempotent runs; concurrency group serializes) so a decision is committed before the next 14:30 UTC open even if GitHub delays one run.
  - [executed] cloud check 47167108018 (Track A diff 1.3e-7, B 0, Track C forecast diff 4.7e-10, review equity identical, DASHBOARD OK); cloud write 47167492598: block 44 = 2026-12-01 DECISION+FILL HOLD (late, forward phase), chain valid (45 blocks). The 2 Dec decision is logged as a late entry once the 3 Dec bar exists.
- **2026-12-04 — Overview chart shows Track C after 30 Nov; notebook regenerated (user request):**
  - `dashboard.py`: new `trackc_forward_curve()` marks the Track C paper portfolio (same as the ledger) at each close from 30 Nov to the newest committed forward session; drawn dotted after a "review ends" marker on the Overview chart, with a caption giving the latest value. Review-window KPIs unchanged. Data come from the forward files the cloud job commits every night, so the chart updates automatically. [executed] curve = $1,205,016.45 (30 Nov), $1,202,036.72 (1 Dec), $1,216,801.84 (2 Dec), equal to ledger blocks 42-44; dashboard_smoke OK (45 blocks). Backup `AUDIT_BACKUP_20261121/dashboard_before_forward_curve_20261204.py`.
  - Found: the PC auto-refresh failed since 3 Dec ("forward paper blocks ... dated after the review window") because `COST_Research_Pipeline.ipynb` had not been regenerated from the fixed `build_notebook.py`. Regenerated (backup `AUDIT_BACKUP_20261121/COST_Research_Pipeline_before_trackc_regen_20261204.ipynb`); the refresh executes it and rebuilds the deck.
