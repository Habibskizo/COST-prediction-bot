# Full project prompt: AMD prediction bot, from the notebook to the automated ledger, dashboard and presentation

> Copy everything below the line into Claude Code, opened in an empty project folder on your laptop.

---

I want to build a complete, leakage-free stock-prediction research project for **AMD (Advanced Micro Devices)**, end to end. It copies a finished project of a friend (same method, done on Costco). Build it in the phases below, **in order**.

At the end of each phase:
- show me what was done and what was executed;
- stop for my OK before the next phase.

Label every result as **executed**, **static inspection** or **proposed**. Never claim a test ran if it didn't.

## 0. Working rules (put them in `CLAUDE.md` first)
**Leakage and evaluation:**
- **No future information.**
  - A decision at the close of day t uses only data known at that close, and it is filled at the **next open** (t+1).
  - A label is usable for training only if its whole outcome horizon ends **before** the validation or test start. This is purging, and it uses the real next-label date.
  - Scalers, thresholds and quantiles are fit on training rows only.
- **Pre-register before computing.** Write the protocol, windows, candidate list and selection rule in `AUDIT_NOTES.md` **before** any result exists. Nothing is re-tuned after seeing confirmation or final-test numbers.
- **The final test runs once.**
  - After it runs, write a lock file (`frozen/HOLDOUT_LOCK.json`); the script refuses to run the final test again.
  - Every model is compared on identical dates, costs and execution, with simple baselines.
- **Honesty.**
  - If buy-and-hold wins, say so.
  - Hypothetical backtests and paper decisions are never "live trading".
  - Disclose what we already know about AMD's price history (a contamination risk).

**Housekeeping:**
- **Never delete.** Archive instead: a dated folder plus `SHA256SUMS.txt`.
- **Back up before editing.** Keep a running `AUDIT_NOTES.md` of decisions, files changed and tests run.
- Fixed seeds, pinned package versions, and a SHA-256 hash of every data snapshot.
- **Auto-compact.** Add `"modelSettings": {"<current model id>": {"autoCompactWindow": 400000}}` to `~/.claude/settings.json` (use the `update-config` skill). Long sessions then continue after automatic summaries; `CLAUDE.md` and `AUDIT_NOTES.md` carry everything important across.

## 1. Data
- **Source:** yfinance `AMD` plus `^GSPC` (S&P 500) as market context; optionally also `^SOX` (semiconductors).
  - Daily bars, `auto_adjust=True` (total return), start 1990 or the earliest available date.
  - The last bar is the last **complete** session. Check NYSE holidays and early closes (13:00 New York).
- **Quality checks:**
  - no bad OHLC rows, non-positive prices or duplicates; report gaps over 5 days and daily moves over 15%;
  - if anything is wrong, **stop and report**; impute nothing;
  - save `data_report.json` and the SHA-256 of each CSV.
- **Freeze:** after this phase the data file is frozen. Later sessions arrive only as separate "forward" folders, never by overwriting it.

## 2. Notebook and pipeline structure
**Code layout:**
- `amd_project/`:
  - `fetch_amd_data.py`
  - `amd_pipeline.py` (features, targets, models, simulators)
  - `qnt_core.py` (shared helpers)
  - `frozen/` (configs and locks)
  - `results/`
  - `tests/`
- `build_notebook.py` generates `AMD_Research_Pipeline.ipynb`, so the notebook is reproducible.
- The notebook re-runs key steps **live**, with `check("name", condition, detail)` calls that print PASS/FAIL. The last cell prints `N / N checks passed`.

**Notebook parts:**
- **Part 0, setup:** environment, configuration, governance (the two ledgers), and where each course requirement is met.
- **Parts 1–2, data:** acquisition and quality control, then exploratory analysis.
- **Part 3, features:** price, trend, volatility, volume, liquidity and market context. Every feature uses information available at the close of t only.
- **Part 4, targets and leakage control:**
  - targets: a 3-class next-day target (SELL/HOLD/BUY with a volatility threshold) and binary next-open up/down targets at horizons 1/3/5;
  - purging;
  - a causality test (shuffle future rows, then check that features don't change).
- **Part 5, models:**
  - **Track A:** an MLP (the deep-learning core), with RobustScaler, purged early stopping and a 5-seed ensemble.
  - **Track B:** a classical model (logistic regression / gradient boosting / random forest grid).
  - **Track C:** a recurrent model (LSTM/GRU) forecasting returns.
- **Part 6, hyperparameter tuning:** on the validation window only. Fixed grid, fixed seeds, scored on balanced accuracy.
- **Part 7, decision layer:**
  - 4 agents (trend, momentum, risk, model) with scores clipped to 0–100, plus a judge;
  - an execution simulator: 2% risk per trade, ATR stops, fees 0.10% + slippage 0.05% per side, USD 1,000,000 start.
- **Part 8, walk-forward engine:** yearly refits on labels whose outcome is before 1 January of each year. Show the training curves of one live refit.
- **Part 9, confirmation window:** report only, no reselection. Include baselines: buy-and-hold, always cash, SMA50 vol-target, Donchian 20/10, and 200 shuffled-signal runs.
- **Part 10, version 2:** low-turnover designs from a **fixed candidate list** with a **pre-registered selection rule**.
  - Example rule: a design qualifies only if, in both sub-periods, its Sharpe ≥ buy-and-hold's and its max drawdown is smaller.
  - If none qualifies, the choice is plain buy-and-hold.
- **Part 11, final test (run once, locked):** every strategy on the same dates and costs. Also include:
  - a drawdown chart;
  - a luck test (the shuffled signal);
  - a naive momentum baseline (5-day);
  - accuracy of every model **against its naive baseline** (majority class / always up);
  - a net-profit statement per strategy (net profit, costs, trades, win rate of closed trades);
  - 17 classic technical rule strategies under the same protocol.
- **Part 11h, review window:** USD 1M cash on <start date, e.g. 1 Oct> for every strategy.
  - Every model is refit **once** on data before that date, using the frozen configs.
  - It runs up to the **latest session** and reads the newest forward results automatically by glob.
  - It ends at <end date, e.g. 30 Nov> close, with buy-and-hold held uninterrupted.
- **Part 12:** error analysis.
- **Part 13, production layer:**
  - daily procedure;
  - the forward update (today's signal);
  - the decision ledger, with integrity checks;
  - the project ledger (a log of file hashes and steps).
- **Part 14:** integrity checklist, limitations and conclusions.

**Metrics everywhere:** class balance, accuracy, balanced accuracy, macro-F1, per-class precision and recall, confusion matrix, log loss and Brier score, signal count, turnover, fees, slippage, return, max drawdown, Sharpe (√252), exposure and benchmark.

**Windows (example; adjust to AMD's history):**

| Window | Dates | Used for |
|---|---|---|
| Train | outcomes before 2012 | fitting |
| Validation | 2012–2015 | tuning and selection only |
| Confirmation | 2016–2020 | report only |
| Final test | 2021 → frozen data end | run once |
| Review window | 1 Oct → 30 Nov of this year | paper decisions |
| Forward | after the review window | paper decisions |

## 3. Two hash-chained ledgers
**`blockchain_ledger.json`** holds the paper decisions of the headline strategy (the v2 selection) in the review window.
- Each block is `{index, data, prev_hash, hash}`, where hash = SHA-256 of the canonical JSON of index + data + prev_hash.
- Block types:
  - **DECISION:** written at the close of t, **before** the next 14:30 UTC open, otherwise refused. It holds the action, target weight, close price, model views (info only), model version and data SHA-256.
  - **FILL:** written after the session. It holds the next-open price, the value at the next close, and `decision_block_hash`.
  - **DECISION+FILL** with `late_entry: true`: for backfills.
  - **REVIEW_END:** once, after the FILL that ends at the window's last close. It records the investor's final value.
- Safety:
  - verify the chain before and after each write;
  - write a timestamped backup, then write atomically (tmp file + `os.replace`);
  - existing blocks are never edited;
  - stop if the portfolio value does not continue the chain;
  - use a lock file.
- When the window closes, write a frozen "SUBMITTED" copy plus its `.sha256`. That is the file the professor receives.
- Include a tamper test: on an in-memory copy, edit one value and check the chain is detected as invalid.

**`project_ledger.json`** is the history: it logs file hashes (notebook, data, configs) and steps, with snapshots in `ledger_snapshots/`.

## 4. Daily forward update
**`amd_project/amd_forward.py`:**
- Fetches the sessions after the frozen end into `data/forward/<date>/`.
- Checks that the frozen history is unchanged. Yahoo re-rounds old prices by about 1e-6; allow that only.
- **Dividends and splits:** if Yahoo rescales the whole adjusted history by one constant factor, rescale the new bars onto the frozen scale and record the factor. Anything else stops the run.
- Flags the latest bar as `provisional` if it was fetched the same day, or if its volume is very low **except on NYSE early-close days** (`NYSE_EARLY_CLOSES`), where low volume is normal.
  - A provisional folder is later archived, never overwritten.
- Refits once at the review start date with the frozen configs.
- **Cross-platform reproducibility:** save a **frozen refit bundle** (Keras weights plus a manifest with SHA-256) trained once on my PC, and **load** it in later runs. Retraining on Linux gives different numbers.
- Checks that the locked review predictions are reproduced (max probability difference about 1e-6).
- Writes `results/forward_<date>_{summary.json, signals.csv, review_equity.csv, review_positions.csv}` with every strategy's value.
- **It never writes the ledgers itself.**

**`amd_project/auto_ledger.py`** subcommands:
- `run`: forward update, then sync, snapshot, receipt, commit and push;
- `sync`, `dry-run`, `verify`, `snapshot`;
- `health`: re-run a missed night, check that GitHub has the same ledger, and alert with a Windows toast plus a GitHub issue through `gh`.

**Calendars:** a set of NYSE holidays plus `last_complete_session()`, because the bar is complete only after the close. Take the time from the GitHub HTTP `Date` header, not the PC clock, which can be wrong.

**Tests in `tests/`, each on a temporary copy of the ledger:**
- DECISION→FILL linkage;
- refusing stale data;
- idempotent re-sync;
- tamper detection;
- refusing a value jump;
- REVIEW_END.

## 5. GitHub repo and cloud writer
1. Make a private GitHub repo for the project.
   - `.gitattributes` with `* -text`, so files are stored byte-for-byte and the SHA-256 checks match on Linux.
   - A `.gitignore` for caches, checkpoints, local logs and lock files.
   - Pinned `requirements-ledger.txt`.
2. Add `.github/workflows/auto-ledger.yml`:
   - **Schedule:** cron `30 22 * * 1-5` (22:30 UTC, after the US close), plus `workflow_dispatch` with a `mode` input of `check` (compute only, nothing committed) or `run` (write, commit, push).
   - **Settings:** `permissions: contents: write`, a `concurrency` group, `timeout-minutes: 90`, Python and pip versions pinned to my PC's.
   - **Commits:** as `github-actions[bot]`, using the built-in `GITHUB_TOKEN`. No personal tokens.
   - **After writing:** verify the chain, check that nothing is left unpushed, and run the dashboard smoke test.
3. **Exactly one writer.** A committed file `amd_project/LEDGER_WRITER` contains `cloud`; when it is `cloud`, the PC never writes tracked files.
   - First run `mode=check` and compare it with my PC (reproduction must pass).
   - Then switch to `cloud` and do one `mode=run`.
4. In repo Settings → Actions → General: allow actions, and set workflow permissions to **Read and write**.

## 6. My laptop: pull-only mirror plus automatic refresh
**Windows scheduled tasks** (registered by `.ps1` installer scripts that **I run myself**):
- **"auto ledger"** (weekdays 23:30 local, about 1 h after the cloud job): `git pull --ff-only`, verify the chain, and alert if the cloud is more than 6 h late.
- **"auto ledger health"** (daily 09:00 and at logon).

**`amd_project/auto_refresh.py`** (hidden, hourly and at logon, plus a `.git/hooks/post-merge` hook after any pull):
1. `git pull`.
2. Compute a key: the newest forward data date plus the ledger tip. If it is unchanged, exit.
3. Execute the notebook into a temporary copy: `nbconvert --execute`.
4. Replace the notebook only if there are 0 cell errors, 0 FAIL lines and `N / N checks passed` is complete; keep one rolling backup.
5. **Guard:** if `blockchain_ledger.json` changed during the run, restore it with `git checkout` and alert.
6. Rebuild the presentation `.pptx` (section 8).
7. Run the dashboard smoke test.
8. Show a toast with the new value and block count.

**Plumbing:**
- A lock file, so two runs never overlap.
- `pythonw` plus `CREATE_NO_WINDOW`, so nothing pops up.
- **At most one retry per day** for data that already failed.
- Never commit or push from the laptop.

## 7. Dashboard (Streamlit, read-only)
- `dashboard.py` reads the results files and both ledgers. It never trains or writes.
- Loaders use `@st.cache_data(ttl=300)`, so new cloud data appears within 5 minutes without a restart.
- **Tabs:**
  - Overview (where USD 1M stands today, current position)
  - Strategy arena (all strategies in the review window, ranked, same dates)
  - Model map
  - Strategy guide
  - Model insights
  - Decision inspector
  - Ledger & integrity (re-verify every hash live; one row per decision)
  - Live signal (the latest DECISION and each model's view)
  - Methodology
- **`tests/dashboard_smoke.py`** uses `streamlit.testing.v1.AppTest` to load every view headless. It asserts:
  - no exception;
  - the review window ends at the newest forward data;
  - the block count equals the ledger's, and the chain is VALID.

  It runs in the cloud job and after every refresh.
- Start the dashboard with `python -m streamlit run dashboard.py` in its own terminal for the demo.

## 8. Presentation (15 minutes including about 4 minutes of live dashboard demo)
**Making it:**
- In Claude: the Artifact tool, `quickstart` with intent `slides`, the Slides type.
- One `<section>` HTML file per slide, with speaker notes in `<aside>`, and one `deck.css`.

**About 13 slides, no appendix:**
1. Cover (the real last ledger blocks shown as a chain)
2. Project in one slide (4 KPIs and an honest verdict)
3. Time-split protocol (proportional bars with the **percentage** of data, dates and row counts)
4. Architecture
5. Final test
6. Key finding (e.g. drawdown)
7. ★ Accuracy vs naive baseline (dark slide, 4 big KPI cards and the notebook chart)
8. Win rates of the strategies
9. Review window ($1M from the start date, latest close)
10. Ledger (DECISION/FILL, tamper test)
11. Live demo
12. Limitations
13. Close

**Screenshots straight from the notebook:**
- `nbconvert --to html --no-input`.
- Find cells by the first line of their source, never by index.
- Isolate each cell with BeautifulSoup (`div.jp-Cell`); keep a single output when needed.
- Take a headless Chrome screenshot (scale 1.5, width 1500), then trim the white margin with PIL.
- Crop charts. Full tables are unreadable on a slide.

**Style:**
- A distinctive palette, e.g. ink `#0F2A2B`, paper `#F7F2E8`, amber `#F2A33A`, teal `#1F7A74`.
- Space Grotesk for titles, Inter for body text, a mono font for hashes.
- Evidence slides use a screenshot plus 3 short points, each with one bold number.
- Each footer names the notebook section and the data date.

**Automatic local copy:** `presentation/build_deck.py` (used by `auto_refresh.py`):
- the slides are templates with `{{FIELDS}}` filled from the newest forward summary and the ledger;
- it re-takes the screenshots of the review-window and ledger cells;
- it renders each slide at 1920×1080 with headless Chrome;
- it writes a `.pptx` with python-pptx, with the notes included; if PowerPoint has the file open, it writes a dated copy.

The online deck cannot update unattended; I update it in a chat session.

**Check:** render a contact sheet of all slides and fix overflow and contrast before showing me.

## 9. Pitfalls we already hit (handle them up front)
- **Cross-platform retraining differences:** load the frozen bundle; don't retrain in the cloud.
- **Special dividends rescaling Yahoo history:** rescale with a constant factor, never silently accept other changes.
- **Half-day sessions flagged provisional by the low-volume test:** exempt the NYSE early-close days.
- **The review window must end at its last close:** the decision at that close fills the next day and belongs to the forward phase.
- **A wrong PC clock:** use the GitHub `Date` header; never edit old blocks to "fix" timestamps, disclose instead.
- **Git line-ending conversion breaks hashes:** use `* -text`.
- **GitHub turns off scheduled workflows after 60 days with no repo activity:** the nightly commits keep the repo active.
- **Low memory on the laptop:** run the dashboard in its own terminal.

## What to hand back after each phase
- the files created or changed;
- what was executed, with the check counts and test lines;
- the open risks;
- what needs my action (installers to run, GitHub settings to change).
