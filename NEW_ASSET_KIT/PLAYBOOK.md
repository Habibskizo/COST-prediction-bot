# Playbook — leakage-free prediction-bot project (as done for COST, 2026-11)

This playbook replays, step by step, the process used on the **COST (Costco)** final project, so that a new session (with no
memory of the original conversation) can apply it to another asset, e.g. **ALGO/USD**. The reference implementation is the
`cost_project/` folder plus `COST_Research_Pipeline.ipynb` and `dashboard.py` in `C:\Users\hp\S7\Prediction BOT`.

> **Instruction to the assistant:** read this file and `CLAUDE.md` before doing anything. Follow the phases in order.
> Ask before any step marked **[ASK]**. Label every result **executed**, **static inspection**, or **proposed**.

---
## Phase 0 — Inventory (read-only)
1. List the folder: notebook(s), data CSVs, `project_ledger.json`, `blockchain_ledger.json`, `project_ledger.py`, requirements.
2. Find the Python that actually works (on this PC `python` is the Windows Store stub → use `C:\Users\hp\anaconda3\python.exe`).
3. Verify both ledgers: `project_ledger.Blockchain().is_valid()`; blockchain hash = `sha256(json.dumps({index, data, prev_hash}, sort_keys=True, default=str))`.
4. Do **not** execute or edit anything yet.

## Phase 1 — Read-only audit of the existing notebook
Report findings with cell numbers, ranked critical / high / medium. The checklist that found real bugs on QNT/COST:
- **Look-ahead in features:** centred rolling windows (`center=True`), `shift(-k)`, swing/pivot points not shifted by K,
  full-sample normalisation, indicators computed on the whole series before splitting.
- **Label leakage / purging:** a training row is eligible at boundary B only if its **outcome date** (incl. the full horizon) is
  **strictly before B**. Check the inner early-stopping split too (85/15 chronological, fit rows' outcomes < first val date).
- **Fit-on-train only:** scalers, thresholds (θ = 0.5·std of training forward returns), quantiles (e.g. ATR 95th pct),
  class weights, feature selection.
- **Tuning on the test:** any hyperparameter, threshold, agent rule, stop or cost chosen after looking at the test period.
- **Execution realism:** decision at close t must fill at the **next open**; fees + slippage both sides; no same-bar stops at
  impossible prices; position sizing uses only known equity.
- **Baselines missing:** buy & hold, always-majority, always-up, simple rules on identical dates/costs.
- **Metrics:** accuracy alone is misleading with imbalanced classes → report balanced accuracy, macro-F1, per-class
  precision/recall, confusion matrix, log-loss vs class prior, directional accuracy, all **in %**.
- **Ledgers:** valid chains; blockchain must contain only test decisions; nothing overwritten silently.

**[ASK]** Present the plan; wait for approval before any change. Back up originals (`AUDIT_BACKUP_<date>/` + SHA256SUMS).

## Phase 2 — Data (one script, refuses to overwrite)
- Reference: `cost_project/fetch_cost_data.py`. yfinance, `auto_adjust=True` (split/dividend-adjusted; for crypto there are
  no dividends), plus a market-context series (COST used ^GSPC; for crypto consider BTC-USD).
- Integrity report (`data_report.json`): rows, start/end, gaps, |daily return| > 15% list (review, keep if genuine), SHA-256.
- Snapshot copy to `data_snapshots/`. Every later script verifies the SHA before running.
- Crypto note: 7-day weeks → no gaps expected; adjust "trading days" wording and the √365 vs √252 annualisation consistently
  (COST used 252; for crypto use 365 everywhere, decided **before** any result).

## Phase 3 — Pre-registered protocol (write it in AUDIT_NOTES.md BEFORE running)
| Window | COST dates | Role |
|---|---|---|
| Train | ≤ 2011 | fit |
| Validation | 2012–2015 | **all tuning / model choice here only** |
| Confirmation | 2016–2020 | checked once, **no retuning** |
| Final test | 2021 → data end | run **once**, `frozen/HOLDOUT_LOCK.json` written first |
| Review window | 1 Oct → 30 Nov 2026 | professor's simulation: **USD 1M cash**, refit once on all data before 1 Oct |

Scale the windows to the asset's history (ALGO starts 2019 → e.g. train 2019-06→2021, validation 2022, confirmation 2023,
final test 2024→Sep 2026, review Oct–Nov 2026). Write the split **before** looking at any result.

Walk-forward: **yearly refits**; each refit trains on rows whose outcome < Jan 1 of the test year.

## Phase 4 — Models (frozen after validation)
**Track A — MLP + agents + judge (3-class SELL/HOLD/BUY)**
- Label: next-day return r; θ = 0.5·std(r on training rows); BUY if r > θ, SELL if r < −θ, else HOLD.
- Features: the 47 features of `qnt_core.ALL_FEATURES` (24 price/volume incl. mean reversion, 10 AMD, 13 ICT; count them with `len()`, never by hand),
  lookback window stacked; RobustScaler fitted on fit rows; balanced class weights.
- Network: Dense h1 = clip(round(2/3·n_in + 3), 16, 64) ReLU + L2 → Dropout → Dense h1//2 ReLU → softmax(3);
  Adam; batch 64; ≤ 100 epochs; early stopping patience 10 on the purged inner split; **5-seed ensemble** (seeds 42–46).
- Tuning: grid lookback {3,5,10,20} × dropout {0.2,0.3,0.5} × L2 {1e-4,1e-3,1e-2} × lr {1e-3,3e-4}; shuffled with
  `random.Random(0)`, first **16 trials × 3 seeds**; pick max mean **balanced accuracy** on validation. (COST: lb 20, dr 0.5, L2 0.01, lr 3e-4.)
- Decision layer (`qnt_core`): agents BUY/SELL/HOLD + judge — HOLD if max prob < 0.40; BUY needs P(BUY) ≥ 0.50 or AMD/ICT
  bullish support and no extreme volatility (ATR% > training 95th pct); SELL symmetric.
- Execution: next-open fills, 2% risk per trade, ATR stop = clip(2·ATR%, 3%, 20%), fee 0.10%, slippage 0.05%.
- Known behaviour: HOLD-dominated → **from a cold cash start it may never buy** (COST review window: 0 trades). This is a
  property of the frozen model, not a bug — do not "fix" it after seeing the test.

**Track B — binary classifier (next-open → following-open up/down)**
- 19 features (SMA gaps, Donchian position, time-series momentum, drawdown, realised vol, ATR, RSI, volume z-score,
  structure, market-context features).
- Grid: H ∈ {1,3,5} × {LR C∈{0.01,0.1,1}, HGB depth∈{2,3} (lr 0.05, 200 iters, L2 1.0, balanced), RF leaf∈{20,50} (300 trees)};
  select max validation balanced accuracy, ties LR < HGB < RF. (COST: HGB depth 2, H = 1.)
- Execution (`simulate_w`): long if P(up) > 0.5, vol-targeted weight min(1, 0.40/rv20), rebalance band 0.10.

**v2 — pre-registered low-turnover designs (decide BEFORE the final test)**
V1 SMA200 filter, V2 SMA200 half, V3 vol-target 25%, V4/V5 crash-risk overlay (HGB/LR, P(20-day < −5%)).
Rule: qualifies only if Sharpe ≥ buy & hold **and** smaller max drawdown in **both** sub-periods; else select **Buy & Hold**.
The selected v2 strategy is the **headline** for the review window (COST: Buy & Hold, $1M → $1,196,428).

**Track C — LSTM/GRU return forecaster + the four agents of the course brief (REQUIRED: `COURSE_BRIEF.md`)**
On COST this was added late (24 Nov 2026), after the test had been opened. **In a new project, build it from the start and freeze it with A/B, before the final test.**
Reference: `cost_project/cost_trackc.py`.
- Target: next open-to-open return r_t = O_{t+2}/O_{t+1} − 1. Its outcome date (t+2) is used for purging.
- Inputs: the Track-B features + log returns over 1, 5 and 10 days, as sequences.
- Scaling: RobustScaler, and target mean/std taken from fit rows only.
- Network: Input → GRU|LSTM(units) → Dropout 0.2 → Dense 16 ReLU → Dense 1. MSE loss, Adam 1e-3, batch 128, ≤ 60 epochs, patience 8.
- Search on validation: cell {GRU, LSTM} × units {16, 32} × lookback {20, 60}, 3 seeds, lowest validation MSE. Then τ ∈ {0, 0.05%, 0.10%} by validation net Sharpe, ties → larger τ. Evaluation uses 5 seeds.
- Agents:
  1. **Forecast:** μ = seed mean, σ = seed std, share of seeds with μ > 0.
  2. **Strategy:** LONG if μ > τ, EXIT if μ < −τ, otherwise keep (hysteresis).
  3. **Risk:** long-only, size min(1, 0.40/rv20); entry blocked if < 60% of seeds agree; **max-loss rule**: portfolio −20% from its peak → flat for 20 sessions.
  4. **Execution:** next open, same costs and band as `simulate_w`. It writes one event record per session with the brief's §9 fields.
- Checks:
  - the agent engine equals `simulate_w` on the same weights;
  - round-trip P&L sums to the equity P&L;
  - a live reproduction of one refit matches within 1e-6.
- Report **MAE and RMSE against the zero forecast and the train-mean forecast**, directional accuracy against "always up", and the Spearman rank correlation.
- COST result: RMSE 1.3948% vs 1.3956% for the zero forecast, i.e. no skill. +90.2% against buy & hold's +208.8%.

**Rule strategies from `Strategies.jpeg` (17 types)** — reference: `cost_project/cost_rules.py`.
- Long-only, with the same engine and costs.
- Parameters: a small standard grid, choice = best net Sharpe on the selection years only.
- Qualification on the confirmation years: net profit > 0, Sharpe ≥ buy & hold **and** a shallower max drawdown (the v2 rule).
- Every indicator passes a truncation test.
- The final test is reported for **all** strategies. Never adopt one because it looked good on the test.
- COST result: none qualified, and none beat buy & hold on the test.

**Net-profit statement (course §8)** — one table per test window, for every strategy:
- V_0, V_T, costs (fees + slippage), gross profit = V_T + costs − V_0, net profit = V_T − V_0 (check the identity);
- return, CAGR, max drawdown, Sharpe;
- transactions, closed round trips, win rate (closed), and whether a position is still open at the end.

**Course-compliance map:** a notebook section (0.6) that maps every requirement of `COURSE_BRIEF.md` to the notebook part that meets it, with a status: ✅ met, or ⚠ met with a stated deviation.

## Phase 5 — Evaluation & honesty checks
- Same dates, costs and execution for every strategy; baselines: buy & hold, Donchian 20/10, SMA50 vol-target, always cash.
- Tier-0/1 baseline table on confirmation only (always up, majority, yesterday's direction, RSI<50, Close>SMA50, LR, RF, GB).
- **Shuffled-signal test**: 200 date-permutations of the model's probabilities, `default_rng(0)`.
- Error analysis by year and by volatility regime (terciles fixed on pre-confirmation data).
- **Naive momentum baselines** (1-day, 5-day: hold if C_t > C_{t−N}), with a leakage audit: exact definition, truncation test
  (300 dates, data ≤ t), future-poisoning test, independent next-open execution loop, outcome-after-decision, and a
  "peek one day ahead" illustration. Report on **all** windows; never promote a rule found after seeing the test.
- Every number in the notebook is re-computed live and `check()`-ed against the official result files (COST: 58/58).

## Phase 6 — Ledgers (user rules)
- **Never create new ledger files.** Use the existing `project_ledger.json` (history: STEP/FILE events via
  `project_ledger.Blockchain().add_event / log_file`) and `blockchain_ledger.json`.
- `blockchain_ledger.json` = **only the review-window decisions of the headline strategy** (one block per session, $1M start,
  model probabilities stored as `model_views_info_only`). Rebuild with a fresh genesis when the window changes; archive every
  previous version first (`cp -n` → `AUDIT_BACKUP_<date>/`), validate before and after, atomic write (`.tmp` + `os.replace`).
- The notebook's sync cell must refuse stray / out-of-window blocks and add 0 blocks on a re-run.

## Phase 7 — Deliverables
1. **Notebook** (reference `COST_Research_Pipeline.ipynb`, generated by a builder script): Parts 0 summary/config ·
   1 data QC · 2 EDA · 3 features + causality proofs · 4 targets & purging · 5 architectures (MLP, LR, gradient boosting
   explained, RF) · 6 tuning · 7 agents/judge/simulator unit tests · 8 walk-forward + live retrain of one refit ·
   9 confirmation + baseline tiers · 10 v2 selection · 11 final test · **11b review window ($1M)** · **11c momentum baselines** ·
   **11d model & strategy map (tree)** · **11e Track C LSTM/GRU + 4 agents** · **11f net-profit statement** · **11g rule strategies** ·
   12 error analysis · 13 production layer + ledgers + tamper test · 14 checklist, limitations, conclusions.
   All accuracies in %; every line chart directly labelled at its end (labels auto-spaced, leader line when moved).
2. **Dashboard** (`dashboard.py`, Streamlit + Plotly, read-only): windows Review / Final / Confirmation; tabs Overview,
   Strategies, Model accuracy, Decisions & ledger, Live signal, Methodology; live hash-chain verification; direct labels;
   validated palette (blue #2a78d6, orange #eb6834, aqua #1baf7a, yellow #eda100, magenta #e87ba4, green #008300 dashed).
   Run: `C:\Users\hp\anaconda3\python.exe -m streamlit run dashboard.py` → http://localhost:8501.
3. `AUDIT_NOTES.md` with every decision, pre-registration and executed test; `project_ledger.json` entries for each step.

## Pitfalls met on COST (do not repeat)
- Text/charts said 62 or 66 features → count unique features programmatically.
- Pipeline objects compare by identity → compare `get_params()` as plain values.
- Windows console cp1252 → run Python with `-X utf8` or write output to a file.
- Bash heredocs with backslashes/quotes break patches → write patch scripts with the file tool.
- `strategy_set` returned a dict, not a DataFrame → check types before `.insert`.
- Re-running an old ledger-sync cell after changing the ledger re-adds or conflicts → stop running notebooks first.
- A tempting post-hoc rule (e.g. "make Track A buy on day 1") is look-ahead → present the pre-registered v2 choice instead.
- Report negative results plainly: on COST no model beat buy & hold on return; Track A's value was lower drawdown.
