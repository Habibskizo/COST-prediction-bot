"""Builds COST_Research_Pipeline.ipynb - the final-project notebook (production-level, fully documented)."""
import os

import nbformat as nbf

C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): C.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================================
md(r'''
# COST (Costco Wholesale) — Machine-Learning Trading Research System
### Final project: deep learning, multi-agent decisions, leakage-free evaluation

| | |
|---|---|
| **Author** | Elhabib EL OUAJRI |
| **Asset** | Costco Wholesale Corporation, ticker **COST** (NASDAQ). The professor approved it to replace QNT/USD. |
| **Market context** | S&P 500 index (`^GSPC`) |
| **Data** | Daily OHLCV, 1986-07-09 → 2026-11-20, split- and dividend-adjusted (Yahoo Finance) |
| **Budget** | USD 1,000,000 virtual capital (simulation only) |
| **Status** | Research complete. The final test ran **once** and is **locked**. The forward paper test is running. |

> **Disclaimer.** Every portfolio figure here is a **hypothetical backtest** or a **paper decision**. Nothing is live trading. Nothing here shows that the strategy is profitable.

---
## Executive summary
**Question.** Can a machine-learning system, combining a neural network with rule-based trading agents, make better daily trading decisions on Costco stock than simply buying and holding it, without using any information from the future?

**Method.** Two model tracks were built and evaluated under a **pre-registered protocol**, written before any result was computed.
- **Track A** is the project's original architecture: a 3-class **neural network** (SELL/HOLD/BUY) feeding three **agents** and a **judge**, executed by a realistic **trading simulator** with stops, position sizing, fees and slippage.
- **Track B** is a **gradient-boosting / logistic / random-forest** trend classifier using trend, volatility and S&P 500 context features.

Every hyperparameter was chosen on **2012–2015** only. The choice was checked on **2016–2020** without any retuning, then tested **once** on **2021 → 2026-11-20**.

**Results (final test, 2021-01-04 → 2026-11-20, USD 1M start, costs included):**

| Strategy | Final value | Return | Sharpe | Max drawdown |
|---|---|---|---|---|
| Buy & hold COST (benchmark) | $3.09M | +208.8% | 0.98 | −31.4% |
| **Track A — MLP + agents + judge** | **$1.82M** | **+82.3%** | **1.07** | **−12.4%** |
| Track B — trend classifier | $0.80M | −20.2% | −0.13 | −39.5% |

**Main strategy since 1 December 2026: Track C — LSTM return forecaster + 4 agents (Part 11e, Part 13.4).**
The decision ledger `blockchain_ledger.json` now records Track C from 1 Oct 2026 until the presentation. **This choice was made after
the review results were known (post-hoc, not pre-registered).** The pre-registered v2 selection was buy & hold. Its ledger is archived
unchanged in `ledger_archive/v2_buyhold/`, and its hashes are recorded in the first block of the new chain. Track C's settings are the
frozen 2012–2015 choices and its weights come from the single refit before 1 Oct; nothing was re-tuned. In the review window Track C
bought at the 2 Oct open and held, so its result equals buy & hold's. In the long tests its forecasts showed **no skill**: RMSE equal
to a zero forecast, and direction accuracy below "always up". Buy & hold remains the bar to beat.

**Review test — the professor's window: USD 1M cash on 1 Oct 2026 (Part 11b; the pre-registered protocol):**

| Strategy, 1 Oct → 20 Nov 2026 | Final value | Return | Max drawdown | Trades |
|---|---|---|---|---|
| **Track C — LSTM + 4 agents (main strategy since 1 Dec 2026, post-hoc)** | **$1,196,428** | **+19.6%** | **−3.5%** | **1 BUY** |
| v2 pre-registered selection: Buy & Hold (benchmark; ledger until 1 Dec) | $1,196,428 | +19.6% | −3.5% | 1 BUY |
| Track B — gradient boosting (refit 1 Oct) | $1,147,378 | +14.7% | −3.5% | 9 |
| Track A — MLP + agents + judge (refit 1 Oct) | $1,000,000 | 0.0% | 0.0% | 0 (HOLD vote on all 37 sessions → stayed in cash) |

**Additions for the course methodology (24 Nov 2026, Parts 0.6, 11e–11g):**

| Addition | Final test 2021–26 | Comment |
|---|---|---|
| **Track C — LSTM return forecaster + 4 agents** (forecast, strategy, risk, execution) | $1.90M · +90.2% · Sharpe 0.69 · max DD −20.6% | RMSE 1.3948% vs 1.3956% for a zero forecast: no forecasting skill |
| 17 technical strategies (`Strategies.jpeg`) | best: MACD +117.7%, EMA 20/50 +108.4% | none qualified on 2016–20; none beat buy & hold |

**Review window, every strategy (Part 11h), USD 1M on 1 Oct → 23 Nov 2026:** headline Buy & Hold **+19.18%**; Track C and ATR breakout tie it; trend rules +9.6% to +16.7% (entered later); Track B +14.3%; mean-reversion rules never traded; pivot bounce −2.65%; Track A 0.0%.

These were added after the final test had been opened. Their settings were chosen on pre-2016 data only and locked before their test, and they are reported beside the pre-registered headline.

**Conclusions**
1. **No model forecasts COST's next-day direction better than simple baselines.** Track A's accuracy is 52.4%, against 61.2% for always predicting the most common class. Track B's is 50.4%, against 53.5% for always predicting "up".
2. **Track A's value is risk control, not prediction.** Its 2% risk-per-trade sizing and ATR stop-losses kept exposure near 41%. That cut the worst drawdown from −31% to −12% and gave a slightly higher Sharpe ratio. In return it captured only about 40% of buy-and-hold's gain.
3. **Track B failed out of sample.** 377 trades cost about $476k in fees and slippage.
4. **A pre-registered "version 2" selection step, with five low-turnover designs, selected plain buy-and-hold.** None of the designs beat it consistently on 2012–2020.

These are honest negative results from a leakage-free pipeline: they reflect what the data supports, not what was hoped for.

---
## Table of contents
| Part | Content |
|---|---|
| 0 | Environment, configuration, reproducibility, governance, and **0.6 course-methodology compliance map** |
| 1 | Data acquisition and quality control |
| 2 | Exploratory data analysis |
| 3 | Feature engineering (61 unique features, causality-tested) |
| 4 | Targets, labels, experimental design and leakage control (purging) |
| 5 | Model architectures: MLP, logistic regression, gradient boosting, random forest |
| 6 | Hyperparameter tuning (validation 2012–2015 only) |
| 7 | Decision layer: agents, judge and execution simulator |
| 8 | Walk-forward engine (yearly refits) |
| 9 | Confirmation 2016–2020, with baseline tiers 0 and 1 |
| 10 | Version 2 design and pre-registered selection |
| 11 | **Final test 2021 → 2026-11-20 (locked)** |
| 11b | **Review test: USD 1M cash, 1 Oct → 30 Nov 2026 (the ledger the professor evaluates)** |
| 11c | Naive momentum baselines (5-day, 1-day): leakage audit and comparison on every window |
| 11d | **Model & strategy map**: tree of every model and strategy, accuracy vs baseline, results side by side |
| 11e | **Track C: GRU/LSTM return forecaster + the four agents of the course brief** (MAE, RMSE, locked test) |
| 11f | **Net profit statement** (V_T − V_0 − costs), transactions and win rate for every strategy |
| 11g | **17 technical strategies from `Strategies.jpeg`**: selected on 2000–15, qualified on 2016–20, all reported on the final test |
| 11h | **Review window 1 Oct → latest session: every strategy** (headline, Tracks A/B/C, baselines, 17 rules) from USD 1M cash |
| 12 | Error analysis |
| 13 | Production layer: runbook, live decision, ledgers |
| 14 | Integrity checklist, limitations and conclusions |
''')

# ===================================================================================== PART 0
md(r'''
---
# Part 0 — Environment, configuration, reproducibility and governance

## 0.1 How to run this notebook
- **Where:** start Jupyter in the `Prediction BOT` folder, the one containing `project_ledger.json` and `blockchain_ledger.json`.
- **Run:** *Kernel → Restart & Run All*. The cells are strictly ordered and no cell relies on hidden kernel state.
- **Runtime:** about 5–10 minutes on a laptop CPU. The slowest steps are the neural-network reproduction check (§8.3) and the shuffled-signal tests.
- **Files this notebook reads (never modifies):**
  - `cost_project/data/*.csv` — the data, hash-verified;
  - `cost_project/frozen/*.json` — the frozen configurations and the holdout lock;
  - `cost_project/results/*` — the artifacts of the official runs.
- **Files this notebook appends to (append-only, chain-verified):**
  - `blockchain_ledger.json` — model **test decisions** only;
  - `project_ledger.json` — project history.

**Design principle: the notebook *re-implements* every step and *proves* it matches the production code.** All logic is written out below so it can be read: features, labels, purging, models, agents, simulator. The official numbers come from the audited production scripts (`cost_project/cost_pipeline.py`, `cost_v2.py`). Each time the notebook rebuilds something, it checks the result against the official artifact and records the outcome in the **integrity checklist** (Part 14).

One step is not re-run by default: the full neural-network grid search (48 network trainings, about 20 minutes). It is loaded from its artifact, and one complete yearly refit is retrained live (§8.3) to show the training reproduces.
''')

code(r'''
# 0.2 Imports, versions and dependency check
import os, sys, json, time, hashlib, random, warnings, itertools
from importlib import metadata as md_
import numpy as np
import pandas as pd
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = os.getcwd()
# Ledger write switches. OFF by default, so running this notebook on any machine changes no file.
# The author's scheduled refresh (cost_project/auto_refresh.py) sets COST_LOG_PROJECT_LEDGER=1.
LOG_PROJECT_LEDGER = os.environ.get("COST_LOG_PROJECT_LEDGER") == "1"     # Part 13.5: append FILE/STEP events
SYNC_DECISION_LEDGER = os.environ.get("COST_SYNC_DECISION_LEDGER") == "1"  # Part 13.4: append missing review blocks
print(f"ledger writes: project ledger {'ON' if LOG_PROJECT_LEDGER else 'OFF (read-only)'} | "
      f"decision ledger {'ON' if SYNC_DECISION_LEDGER else 'OFF (read-only)'}")
REQUIRED_FILES = ["project_ledger.json", "blockchain_ledger.json", "project_ledger.py",
                  "cost_project/data/COST_1D.csv", "cost_project/data/SPX_1D.csv", "cost_project/data/data_report.json",
                  "cost_project/frozen/config_A.json", "cost_project/frozen/config_B.json",
                  "cost_project/frozen/config_v2.json", "cost_project/frozen/HOLDOUT_LOCK.json"]
missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(ROOT, f))]
assert not missing, f"Start Jupyter in the 'Prediction BOT' folder. Missing: {missing}"

REQUIRED_PACKAGES = ["numpy", "pandas", "scikit-learn", "scipy", "tensorflow", "matplotlib", "yfinance"]
versions = {"python": sys.version.split()[0]}
for p in REQUIRED_PACKAGES:
    try: versions[p] = md_.version(p)
    except md_.PackageNotFoundError: versions[p] = "MISSING"
assert "MISSING" not in versions.values(), f"Install the missing packages: {versions}"
display(pd.DataFrame([versions], index=["version"]))

sys.path[:0] = [os.path.join(ROOT, "cost_project"), ROOT]
import cost_pipeline as cp        # official production pipeline (used ONLY to verify this notebook's re-implementation)
import project_ledger as pl       # the project's own ledger module

CHECKS = []                       # integrity checklist, filled throughout the notebook
def check(name, ok, detail=""):
    CHECKS.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))
    assert ok, f"Integrity check failed: {name} {detail}"
''')

md(r'''
## 0.3 Central configuration
Every number that defines the experiment sits in **one** dictionary below. Nothing is hard-coded further down. This makes the experiment auditable and reproducible.

- **Dates.** These are the pre-registered windows. Each boundary is a *decision* date. A training label is used only if its **outcome date** falls strictly before the boundary; this is the purging rule, see Part 4.
- **Costs.** 0.10% commission plus 0.05% slippage on every buy and every sell, deliberately conservative for a large-cap stock.
- **Seeds.** These fix every random process (network initialisation, tree sampling, shuffles).
''')

code(r'''
CONFIG = {
    # --- data
    "tickers": {"asset": "COST", "market": "^GSPC"}, "auto_adjust": True,
    # --- experimental windows (decision dates)
    "selection_train_outcome_before": "2012-01-01",
    "validation": ("2012-01-01", "2015-12-31"),
    "confirmation_years": (2016, 2020),
    "holdout_first_year": 2021,
    # --- Track A (MLP) - fixed protocol settings
    "theta_mult": 0.5, "horizon_A": 1, "ensemble_seeds": 5, "search_seeds": 3, "max_epochs": 100,
    "early_stopping_patience": 10, "batch_size": 64, "inner_val_frac": 0.15,
    "mlp_grid": {"lookback": [3, 5, 10, 20], "dropout": [0.2, 0.3, 0.5], "l2": [1e-4, 1e-3, 1e-2], "lr": [1e-3, 3e-4]},
    "mlp_trials": 16, "mlp_grid_shuffle_seed": 0,
    # --- Track B (trend classifier)
    "B_grid": {"H": [1, 3, 5], "LR_C": [0.01, 0.1, 1.0], "HGB_depth": [2, 3], "RF_min_leaf": [20, 50]},
    "vol_target": 0.40, "rebalance_band": 0.10, "p_threshold": 0.5,
    # --- portfolio / execution
    "initial_usd": 1_000_000.0, "fee": 0.001, "slippage": 0.0005,
    "risk_per_trade": 0.02, "stop_atr_mult": 2.0, "stop_clip": (0.03, 0.20), "max_buy_frac": 0.5,
    "atr_extreme_quantile": 0.95,
    # --- statistics
    "annualisation_days": 252, "shuffle_runs": 200, "seed": 42,
}
SEED = CONFIG["seed"]; random.seed(SEED); np.random.seed(SEED)
INITIAL, FEE, SLIP = CONFIG["initial_usd"], CONFIG["fee"], CONFIG["slippage"]
VAL_START, VAL_END_EXCL = pd.Timestamp("2012-01-01"), pd.Timestamp("2016-01-01")
DATA, FROZEN, RES = (os.path.join(ROOT, "cost_project", x) for x in ("data", "frozen", "results"))
display(pd.Series({k: (json.dumps(v) if isinstance(v, (dict, tuple, list)) else v) for k, v in CONFIG.items()},
                  name="value").to_frame())
''')

md(r'''
## 0.4 Chart style
- Every strategy keeps the **same colour in every chart**: buy-and-hold blue, Track A orange, Track B aqua, Donchian yellow, SMA50 vol-target pink. The palette was checked with a colour-vision-deficiency validator.
- Lines are labelled directly at their right end, so no chart depends on colour alone. Every chart has a matching table.
''')

code(r'''
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
def pct(x, dec=1):
    """Format a 0-1 ratio as a percentage string (accuracy-type metrics)."""
    return f"{100 * x:.{dec}f}%"
def pct_cols(df, cols, dec=1):
    """Copy of df with the given 0-1 ratio columns shown as percentages (display only; data stays numeric)."""
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: pct(v, dec) if pd.notna(v) else "")
    return out
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
COL = {"Buy & Hold": "#2a78d6", "Track A": "#eb6834", "Track B": "#1baf7a", "Donchian 20/10": "#eda100",
       "SMA50 vol-target": "#e87ba4"}
SINGLE = "#2a78d6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
                     "axes.titlesize": 12, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})

def new_ax(title, ylabel=None, figsize=(11, 4.4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, color=INK); ax.grid(axis="y", color=GRID, lw=0.6)
    if ylabel: ax.set_ylabel(ylabel)
    return fig, ax

def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)

def plot_lines(series, title, ylabel, scale=1.0, fmt="{:.2f}", pad_days=420, figsize=(11, 4.6), datefmt="%Y"):
    """series: list of (label, pd.Series, colour). One axis, 2px lines, direct end labels + legend."""
    fig, ax = new_ax(title, ylabel, figsize)
    ends = []
    for lab, s, c in series:
        s = s.dropna() / scale
        ax.plot(s.index, s.values, color=c, lw=2, label=lab, ls="--" if "momentum" in lab else "-")   # dashed = secondary encoding
        ax.plot(s.index[-1], s.iloc[-1], "o", color=c, ms=6, mec=SURFACE, mew=1.5)
        ends.append([s.iloc[-1], s.index[-1], f"{lab}  {fmt.format(s.iloc[-1])}", c])
    lo, hi = ax.get_ylim(); gap = 0.06 * (hi - lo)          # direct labels, pushed apart when lines end close together
    ends.sort(key=lambda e: e[0]); prev = -np.inf
    for e in ends:
        y = max(e[0], prev + gap); prev = y
        xt = e[1] + pd.Timedelta(days=max(pad_days * 0.04, 0.4))
        if y != e[0]:                                        # leader line in the series colour when the label was moved
            ax.plot([e[1], xt], [e[0], y], color=e[3], lw=1, clip_on=False)
        ax.annotate(e[2], (e[1], e[0]), xytext=(xt + pd.Timedelta(days=max(pad_days * 0.01, 0.1)), y), textcoords="data",
                    va="center", fontsize=9, color=INK, annotation_clip=False)
    ax.set_ylim(lo, max(hi, prev + gap * 0.6))
    first = min(s.dropna().index[0] for _, s, _ in series); last = max(s.dropna().index[-1] for _, s, _ in series)
    ax.set_xlim(right=mdates.date2num(last) + pad_days)
    ax.set_xticks([t for t in ax.get_xticks() if mdates.date2num(first) - 1 <= t <= mdates.date2num(last)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter(datefmt)); ax.legend(loc="upper left")
    plt.tight_layout(); plt.show()

def confusion_plot(cm, labels, title, ax):
    cm = np.asarray(cm); ax.imshow(cm, cmap=BLUES)
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(title, color=INK)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.55 else INK)
    ax.grid(False)
print("chart style ready")
''')

md(r'''
## 0.5 Governance: the two ledgers
The project keeps two separate, tamper-evident **hash chains**. In each one, a block stores the SHA-256 hash of the previous block, so any later edit breaks the chain and is detected.

| File | Contents | Audience |
|---|---|---|
| `project_ledger.json` | Every step, configuration and file version (with snapshots in `ledger_snapshots/`) | Project history and audit trail |
| `blockchain_ledger.json` | **Only the decisions of the USD 1M review test, 1 Oct – 30 Nov 2026** — headline strategy (v2 Buy & Hold) (BUY / SELL / HOLD) with their probabilities, prices and portfolio value | Evaluating test performance |

Both chains are verified *before* this notebook writes anything (Part 13).
''')

code(r'''
PL = pl.Blockchain(os.path.join(ROOT, "project_ledger.json"))
ok, msg = PL.is_valid()
check("project_ledger.json chain valid at start", ok, f"{len(PL.chain)} blocks, {msg}")
''')

md(r'''
## 0.6 Course methodology: where each requirement is met
This table maps the course brief (*Investissement financier simulé avec des agents autonomes et une blockchain*) to this notebook. Status: ✅ met · ⚠ met with a stated deviation.

| # | Requirement of the brief | Where | Status |
|---|---|---|---|
| 1 | Asset & data: the brief proposes XAU/USD (Kaggle, MetaTrader 4), daily | **COST (Costco), daily, Yahoo Finance, 1993 → 2026-11-20**: the asset change was approved by the professor. Frozen files with SHA-256 hashes (Part 1) | ⚠ approved change of asset |
| 2 | Step 1 — exploration, cleaning, visualisation, returns | Part 1 (quality control), Part 2 (prices, returns, volatility, drawdowns, market beta) | ✅ |
| 3 | Preprocessing: normalisation, returns, time windows, technical indicators | Parts 3–4: 61 causal features; scalers fitted on training rows only; 20- and 60-session windows; RSI, ATR, moving averages, Donchian, volatility | ✅ |
| 4 | Step 2 — **LSTM or GRU** forecasting the **return at a defined horizon** | **Track C (Part 11e)**: GRU/LSTM regression of the next open-to-open return, cell chosen on validation. Track A (MLP classifier) and Track B (gradient boosting) are kept as comparison models | ✅ (Track C added 24 Nov 2026, see 11e) |
| 5 | Step 3 — chronological **train / validation / test** split | train < 2012 · validation 2012–15 · confirmation 2016–20 · **final test 2021–26 (locked)** · review test Oct–Nov 2026; purging by outcome date (Part 4) | ✅ |
| 6 | Step 4 — predefined rules from forecasts to actions | Track A: agents + judge (7.2–7.3); Track C: strategy agent with threshold τ fixed on validation (11e) | ✅ |
| 7 | Step 5 — virtual portfolio, **fixed initial capital**, buy/sell/hold, costs | USD 1,000,000; 0.10% commission + 0.05% slippage per side; fills at the **next open** (7.5–7.7) | ✅ |
| 8 | **Four agents**: forecast, strategy, risk, execution & traceability, running automatically each period | Track C implements the four explicitly (11e); the table there maps Track A's components onto the same four roles | ✅ |
| 9 | Risk agent: cash, position size, exposure limits, **maximum-loss rules** | Track A: 2% risk sizing, ATR stop-loss, extreme-volatility veto; Track C: vol-targeted size ≤ 100%, uncertainty veto, **20% drawdown circuit breaker**; long-only, no leverage | ✅ |
| 10 | Step 6 — **blockchain** shared with the professor: date/time, agent id, forecast used, signal, action, quantity, value before/after, block id, hash | `blockchain_ledger.json` (13.4): every field present; SHA-256 chained blocks; verified before and after every write; tamper demonstration. The decision time is the **close (16:00 New York)** of `datetime`, and the fill is at the next open (`fill_date`) | ✅ |
| 11 | Dashboard: net profit, return, drawdown, decisions, verifiable history | `dashboard.py` (Streamlit): equity, drawdowns, decision inspector, ledger verification, live signal | ✅ |
| 12 | Step 7 — metrics: **net profit = V_T − V_0 − costs**, total and annualised return, max drawdown, Sharpe, **number of trades, win rate, MAE, RMSE** | Part 11f (net-profit statement, trades, win rate, all strategies); 11e.2 (MAE, RMSE vs naive forecasts); Parts 9, 11, 11b | ✅ |
| 13 | Benchmarks: **Buy & Hold** and a **simple technical rule** | Buy & Hold; Donchian 20/10; SMA50 vol-target; 5-day momentum (Parts 9.4, 11, 11c) | ✅ |
| 14 | **No future data** in training or past decisions; costs and execution rules included | causality proofs (3.5), purging (4.2–4.4), next-open execution, costs in every result | ✅ |
| 15 | Evaluation on **independent test data**, comparing strategies with risk and costs | final test run once and locked (Part 11); review test locked (11b); Track C locked (11e) | ✅ |
| 16 | Deliverables: code, prepared database, ledger, dashboard, report | `cost_project/*.py`; `cost_project/data/` + feature tables; `blockchain_ledger.json`; `dashboard.py`; this notebook + `AUDIT_NOTES.md` | ✅ |

The brief sets profit maximisation as the **design objective** and states that no profitability can be guaranteed. The results here agree: **no strategy beat buy & hold on net profit** in the final test.
''')

# ===================================================================================== PART 1
md(r'''
---
# Part 1 — Data acquisition and quality control

## 1.1 Source and adjustment choices
- **Source.** Daily bars come from Yahoo Finance, downloaded once by `cost_project/fetch_cost_data.py` and frozen with a SHA-256 hash. The notebook never downloads data, so every run sees **exactly the same bytes**.
- **Adjustment (`auto_adjust=True`).** Open, High, Low and Close are adjusted for stock splits (COST split 2:1 in 1991, 1992 and 2000) and for dividends, including the special dividends. A return computed on these prices is therefore a **total return**, which is what an investor actually earns. Without the adjustment, a split would look like a 50% crash.
- **Market context.** The S&P 500 (`^GSPC`) closes at 16:00 New York time, the same moment as COST. Its close on day *t* is therefore known at the decision time *t*, with no look-ahead.
- **Rows are trading days.** Every window (20-day average and so on) counts **sessions**, not calendar days.
''')

code(r'''
# 1.2 Load the frozen data and verify the hashes
REPORT = json.load(open(os.path.join(DATA, "data_report.json")))
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()
for t, f in (("COST", "COST_1D.csv"), ("^GSPC", "SPX_1D.csv")):
    check(f"{f} SHA-256 matches the download record", sha256(os.path.join(DATA, f)) == REPORT[t]["sha256"],
          REPORT[t]["sha256"][:16] + "…")
raw = pd.read_csv(os.path.join(DATA, "COST_1D.csv"), index_col=0, parse_dates=True)
spx = pd.read_csv(os.path.join(DATA, "SPX_1D.csv"), index_col=0, parse_dates=True)
print(f"COST : {raw.index.min().date()} → {raw.index.max().date()}  ({len(raw):,} sessions)")
print(f"^GSPC: {spx.index.min().date()} → {spx.index.max().date()}  ({len(spx):,} sessions)")
display(pd.concat([raw.head(3), raw.tail(3)]).round(4))
''')

md(r'''
## 1.3 Quality-control report
A production pipeline must **refuse** bad data rather than repair it quietly. Every check below is a hard stop: the project rule is *never invent or impute prices*.
''')

code(r'''
def quality_report(df, name, need_volume=True):
    px = df[["Open", "High", "Low", "Close"]]
    gaps = df.index.to_series().diff().dt.days
    r = {"rows": len(df), "first": df.index.min().date(), "last": df.index.max().date(),
         "duplicate dates": int(df.index.duplicated().sum()), "missing values": int(df.isna().any(axis=1).sum()),
         "non-positive prices": int((px <= 0).any(axis=1).sum()),
         "OHLC inconsistent (High<max or Low<min)": int(((df.High < px.max(axis=1) - 1e-9) | (df.Low > px.min(axis=1) + 1e-9)).sum()),
         "zero-volume days": int((df.Volume <= 0).sum()) if need_volume else "n/a",
         "gaps > 5 calendar days": ", ".join(str(x.date()) for x in gaps[gaps > 5].index) or "none",
         "|daily return| > 15%": int((df.Close.pct_change().abs() > 0.15).sum())}
    return pd.Series(r, name=name)
QC = pd.concat([quality_report(raw, "COST"), quality_report(spx, "^GSPC", need_volume=False)], axis=1)
display(QC)
hard = ["duplicate dates", "missing values", "non-positive prices", "OHLC inconsistent (High<max or Low<min)"]
check("no duplicate / missing / non-positive / inconsistent OHLC rows", (QC.loc[hard].astype(int) == 0).all().all())
check("no zero-volume COST sessions", QC.loc["zero-volume days", "COST"] == 0)
check("every COST date exists in ^GSPC", len(raw.index.difference(spx.index)) == 0)
big = raw.Close.pct_change().loc[lambda s: s.abs() > 0.15]
display(Markdown("**Daily moves above 15% (reviewed, kept: they are genuine market events):**"))
display(big.round(4).to_frame("daily return"))
''')

md(r'''
**Reading the report.**
- The only long gap, 2001-09-17, is the market closure after the September 11 attacks. It is real, not missing data.
- The seven large daily moves all fall between 1986 and 2003, when COST was a much smaller company and earnings surprises moved it sharply. They are kept, because deleting real extreme days would make the backtest look safer than reality.
- No row was modified.
''')

# ===================================================================================== PART 2
md(r'''
---
# Part 2 — Exploratory data analysis
The analysis sets the **benchmark**. If COST rose steadily, then any strategy that spends time in cash has to *earn* its way past simply holding the stock.
''')

code(r'''
# 2.1 Price history on a log scale, with the experimental windows marked
fig, ax = new_ax("COST adjusted close (log scale) and the experimental windows", "USD (log scale)", (12, 4.8))
ax.semilogy(raw.index, raw.Close, color=SINGLE, lw=1.5)
spans = [("selection training", raw.index.min(), "2011-12-31"), ("validation", "2012-01-01", "2015-12-31"),
         ("confirmation", "2016-01-01", "2020-12-31"), ("FINAL TEST (locked)", "2021-01-01", raw.index.max())]
shades = ["#f3f2ef", "#e9e8e4", "#dedcd6", "#cfcdc6"]
for (lab, a, b), sh in zip(spans, shades):
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=sh, zorder=0)
    ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, 0.04, lab, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=9, color=INK)
plt.tight_layout(); plt.show()
''')

code(r'''
# 2.2 Return and risk statistics by window
ANN = CONFIG["annualisation_days"]
def stats(close):
    r = close.pct_change().dropna(); yrs = (close.index[-1] - close.index[0]).days / 365.25
    return {"sessions": len(r), "CAGR %": 100 * ((close.iloc[-1] / close.iloc[0]) ** (1 / yrs) - 1),
            "ann. volatility %": 100 * r.std() * np.sqrt(ANN), "Sharpe (rf=0)": r.mean() / r.std() * np.sqrt(ANN),
            "max drawdown %": 100 * (close / close.cummax() - 1).min(), "up days %": 100 * (r > 0).mean(),
            "skew": r.skew(), "excess kurtosis": r.kurt()}
W = {"full history": (None, None), "selection train (<2012)": (None, "2011-12-31"), "validation 2012-15": ("2012", "2015"),
     "confirmation 2016-20": ("2016", "2020"), "final test 2021-26": ("2021", None)}
display(pd.DataFrame({k: stats(raw.Close.loc[a:b]) for k, (a, b) in W.items()}).T.round(3))
''')

md(r'''
**Interpretation.**
- COST compounded at roughly 15–21% a year in every window, with a Sharpe ratio near 1. That is an exceptionally strong, steady trend.
- Only about **52–53% of days are up days**, so daily direction is close to a coin flip, while the *drift* is strong.
- The returns have fat tails (excess kurtosis well above 0), so extreme days happen far more often than a normal distribution predicts. This is why the simulator uses **ATR-based stops** and **risk-based sizing**.
''')

code(r'''
# 2.3 Calendar-year returns (table + chart)
yearly = raw.Close.resample("YE").last().pct_change().dropna() * 100
yearly.index = yearly.index.year
fig, ax = new_ax("COST calendar-year total return (%)", "%", (12, 3.8))
ax.bar(yearly.index, yearly.values, color=SINGLE, width=0.75)
ax.axhline(0, color=INK2, lw=0.8)
for y in (2008, 2022, yearly.index[-1]):
    if y in yearly.index: ax.annotate(f"{yearly[y]:.0f}%", (y, yearly[y]), ha="center", fontsize=8, color=INK,
                                      xytext=(0, 4 if yearly[y] > 0 else -12), textcoords="offset points")
plt.tight_layout(); plt.show()
print("years up:", int((yearly > 0).sum()), "of", len(yearly), "| worst:", yearly.idxmin(), f"{yearly.min():.1f}%",
      "| best:", yearly.idxmax(), f"{yearly.max():.1f}%")
''')

code(r'''
# 2.4 Volatility regime and drawdowns (two separate charts - never a dual axis)
lr_ = np.log(raw.Close).diff()
rv = lr_.rolling(20).std() * np.sqrt(ANN) * 100
fig, ax = new_ax("20-day realised volatility, annualised (%)", "%", (12, 3.4))
ax.plot(rv.index, rv, color=SINGLE, lw=1); plt.tight_layout(); plt.show()
dd = (raw.Close / raw.Close.cummax() - 1) * 100
fig, ax = new_ax("Drawdown from previous peak (%)", "%", (12, 3.4))
ax.fill_between(dd.index, dd, 0, color=SINGLE, alpha=0.35, lw=0); ax.plot(dd.index, dd, color=SINGLE, lw=1)
plt.tight_layout(); plt.show()
worst = dd.idxmin(); print(f"deepest drawdown {dd.min():.1f}% on {worst.date()}")
''')

code(r'''
# 2.5 Relationship with the market: rolling 1-year beta and correlation to the S&P 500
rc, rm = raw.Close.pct_change(), spx.Close.reindex(raw.index).pct_change()
beta = rc.rolling(252).cov(rm) / rm.rolling(252).var(); corr = rc.rolling(252).corr(rm)
fig, ax = new_ax("Rolling 252-day beta of COST to the S&P 500", "beta", (12, 3.2))
ax.plot(beta.index, beta, color=SINGLE, lw=1.2); ax.axhline(1, color=INK2, lw=0.8, ls=":")
plt.tight_layout(); plt.show()
print(f"median beta {beta.median():.2f} | median correlation {corr.median():.2f} | last beta {beta.dropna().iloc[-1]:.2f}")
''')

md(r'''
**EDA conclusion.**
- COST is a **defensive, low-beta stock**: beta is usually below 1, so it moves less than the market.
- It has a long, persistent upward drift.
- So the right benchmark is **buy-and-hold**, and a credible model has to beat it on **risk-adjusted** terms (Sharpe ratio, drawdown), not only on raw return.
''')

# ===================================================================================== PART 3
md(r'''
---
# Part 3 — Feature engineering
## 3.1 Principles
1. **Causality.** A feature on day *t* uses only the open, high, low, close and volume of days ≤ *t*. Nothing is shifted backwards (`shift(-k)`) and nothing is backward-filled (`bfill`). This is **proved by test** in §3.5.
2. **Scale-free.** Every feature is a ratio, return, z-score or flag, so it means the same thing at a price of $10 (1990) as at $1,000 (2026).
3. **Fixed definitions.** The 47 Track-A features are a **verbatim port** of the original QNT research notebook (cell 13). Nothing was re-engineered for COST, which avoids "feature fishing" on the new asset.

## 3.2 Feature families
| Family | Count | Idea |
|---|---|---|
| **BASE_CORE** | 6 | returns, ATR, RSI, distance to the 20-day average, volume change |
| **MR**, mean reversion | 4 | how far the log-price sits from its 20/40-day mean, in standard deviations |
| **TECH**, technical | 14 | log-returns, volatility, volume z-scores, MACD, Bollinger, candle range and location, momentum |
| **AMD**, accumulation / manipulation / distribution | 10 | a tight range ("accumulation"), a false break of the range ("sweep"), then a move away ("distribution") |
| **ICT**, market structure | 13 | swing-pivot breaks (BOS), market-structure shifts (MSS), liquidity grabs, fair-value gaps, order blocks, premium/discount position |
| **TREND**, Track B | 11 | distance to the 20/50/100/200-day averages, Donchian position, time-series momentum, 90-day drawdown, realised volatility |
| **MARKET**, Track B | 4 | S&P 500 trend, momentum and volatility; COST's return relative to the S&P 500 |

The full **feature dictionary** with formulas is printed in §3.6.
''')

code(r'''
# 3.3 Track-A features: verbatim port of the original research notebook (cell 13)
BASE_CORE = ["ret1", "ret5", "atr_pct", "rsi14", "sma_ratio", "vol_chg"]
MR = ["mr_z20", "mr_z40", "mr_ma_gap_5_40", "mr_signal"]
TECH = ["log_ret1", "log_ret5", "log_ret10", "volatility10", "volatility20", "volume_ratio20", "volume_z20", "macd_pct",
        "macd_signal_gap_pct", "bb_z20", "range_pct", "close_location", "momentum10", "momentum20"]
AMD = ["bandwidth", "acc", "sweep_down", "sweep_up", "amd_bull", "amd_bear", "dist_up", "dist_down", "days_since_sweep", "sweep_size"]
ICT = ["bos_up", "bos_down", "mss_up", "mss_down", "liq_prev_low", "liq_prev_high", "liq_wk_low", "liq_wk_high",
       "fvg_bull", "fvg_bear", "ob_bull", "ob_bear", "pd_pos"]
FEATS_A = BASE_CORE + MR + TECH + AMD + ICT

def build_features(df, K=3):
    """All features use data <= t only. K = bars needed to confirm a swing pivot."""
    d = df.copy()
    # ---- BASE_CORE
    d["ret1"], d["ret5"] = d.Close.pct_change(), d.Close.pct_change(5)
    d["vol_chg"] = d.Volume / d.Volume.rolling(20).mean() - 1
    tr = pd.concat([d.High - d.Low, (d.High - d.Close.shift()).abs(), (d.Low - d.Close.shift()).abs()], axis=1).max(axis=1)
    atr_abs = tr.rolling(14).mean()                                   # Average True Range (14)
    d["atr_pct"] = atr_abs / d.Close
    delta = d.Close.diff()
    d["rsi14"] = 100 - 100 / (1 + delta.clip(lower=0).rolling(14).mean() / (-delta.clip(upper=0)).rolling(14).mean())
    d["sma_ratio"] = d.Close / d.Close.rolling(20).mean() - 1
    # ---- TECH
    d["log_ret1"] = np.log(d.Close / d.Close.shift(1))
    d["log_ret5"] = np.log(d.Close / d.Close.shift(5))
    d["log_ret10"] = np.log(d.Close / d.Close.shift(10))
    d["volatility10"] = d.log_ret1.rolling(10, min_periods=10).std()
    d["volatility20"] = d.log_ret1.rolling(20, min_periods=20).std()
    vm, vs = d.Volume.rolling(20, min_periods=20).mean(), d.Volume.rolling(20, min_periods=20).std()
    d["volume_ratio20"] = d.Volume / vm.replace(0, np.nan)
    d["volume_z20"] = (d.Volume - vm) / vs.replace(0, np.nan)
    e12 = d.Close.ewm(span=12, adjust=False, min_periods=12).mean(); e26 = d.Close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = e12 - e26; sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_pct"], d["macd_signal_gap_pct"] = macd / d.Close, (macd - sig) / d.Close
    bm, bs = d.Close.rolling(20, min_periods=20).mean(), d.Close.rolling(20, min_periods=20).std()
    d["bb_z20"] = (d.Close - bm) / bs.replace(0, np.nan)
    d["range_pct"] = (d.High - d.Low) / d.Close
    d["close_location"] = ((d.Close - d.Low) / (d.High - d.Low).replace(0, np.nan)).clip(0, 1)
    d["momentum10"], d["momentum20"] = d.Close / d.Close.shift(10) - 1, d.Close / d.Close.shift(20) - 1
    # ---- AMD: accumulation (tight 10-day range) -> sweep (false break) -> distribution (move away)
    d["rng_high"], d["rng_low"] = d.High.shift(1).rolling(10).max(), d.Low.shift(1).rolling(10).min()
    d["rng_mid"] = (d.rng_high + d.rng_low) / 2
    d["bandwidth"] = (d.rng_high - d.rng_low) / d.rng_mid
    d["acc"] = (d.bandwidth < d.bandwidth.rolling(90).quantile(0.4)).astype(int)
    d["sweep_down"] = ((d.Low < d.rng_low) & (d.Close > d.rng_low)).astype(int)
    d["sweep_up"] = ((d.High > d.rng_high) & (d.Close < d.rng_high)).astype(int)
    d["amd_bull"] = ((d.acc == 1) & (d.sweep_down == 1)).astype(int)
    d["amd_bear"] = ((d.acc == 1) & (d.sweep_up == 1)).astype(int)
    d["dist_up"] = ((d.amd_bull.rolling(4).max() == 1) & (d.Close > d.rng_mid)).astype(int)
    d["dist_down"] = ((d.amd_bear.rolling(4).max() == 1) & (d.Close < d.rng_mid)).astype(int)
    sweep_any = (d.sweep_down + d.sweep_up) > 0
    d["days_since_sweep"] = d.groupby(sweep_any.cumsum()).cumcount().clip(upper=30)
    d["sweep_size"] = np.where(d.sweep_down == 1, d.rng_low - d.Low, np.where(d.sweep_up == 1, d.High - d.rng_high, 0.0)) / atr_abs
    # ---- ICT market structure. A pivot at t-K is only CONFIRMED at t (it needs K later bars), hence shift(K).
    is_sh = d.High == d.High.rolling(2 * K + 1, center=True).max()
    is_sl = d.Low == d.Low.rolling(2 * K + 1, center=True).min()
    d["last_sh"] = d.High.shift(K).where(is_sh.shift(K, fill_value=False)).ffill()
    d["last_sl"] = d.Low.shift(K).where(is_sl.shift(K, fill_value=False)).ffill()
    d["bos_up"] = ((d.Close > d.last_sh.shift(1)) & (d.Close.shift(1) <= d.last_sh.shift(1))).astype(int)
    d["bos_down"] = ((d.Close < d.last_sl.shift(1)) & (d.Close.shift(1) >= d.last_sl.shift(1))).astype(int)
    brk = pd.Series(np.where(d.bos_up == 1, 1.0, np.where(d.bos_down == 1, -1.0, np.nan)), index=d.index)
    trend = brk.ffill().fillna(0)
    d["mss_up"] = ((d.bos_up == 1) & (trend.shift(1) == -1)).astype(int)
    d["mss_down"] = ((d.bos_down == 1) & (trend.shift(1) == 1)).astype(int)
    d["liq_prev_low"] = ((d.Low < d.Low.shift(1)) & (d.Close > d.Low.shift(1))).astype(int)
    d["liq_prev_high"] = ((d.High > d.High.shift(1)) & (d.Close < d.High.shift(1))).astype(int)
    wk_hi, wk_lo = d.High.shift(1).rolling(7).max(), d.Low.shift(1).rolling(7).min()
    d["liq_wk_high"] = ((d.High > wk_hi) & (d.Close < wk_hi)).astype(int)
    d["liq_wk_low"] = ((d.Low < wk_lo) & (d.Close > wk_lo)).astype(int)
    d["fvg_bull"], d["fvg_bear"] = (d.Low > d.High.shift(2)).astype(int), (d.High < d.Low.shift(2)).astype(int)
    d["ob_bull"] = ((d.ret1 > 1.5 * d.atr_pct.shift(1)) & (d.Close.shift(1) < d.Open.shift(1))).astype(int)
    d["ob_bear"] = ((d.ret1 < -1.5 * d.atr_pct.shift(1)) & (d.Close.shift(1) > d.Open.shift(1))).astype(int)
    d["pd_pos"] = ((d.Close - d.last_sl) / (d.last_sh - d.last_sl)).clip(-0.5, 1.5)
    # ---- Mean reversion (log-price z-scores)
    lc = np.log(d.Close.where(d.Close > 0))
    m5, m20, m40 = (lc.rolling(w, min_periods=w).mean() for w in (5, 20, 40))
    s20, s40 = lc.rolling(20, min_periods=20).std(), lc.rolling(40, min_periods=40).std()
    d["mr_z20"], d["mr_z40"] = (lc - m20) / s20.replace(0, np.nan), (lc - m40) / s40.replace(0, np.nan)
    d["mr_ma_gap_5_40"] = (m5 - m40) / s40.replace(0, np.nan)
    d["mr_signal"] = np.select([d.mr_z40 <= -1.0, d.mr_z40 >= 1.0], [1, -1], default=0).astype(int)
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS_A)
print(len(FEATS_A), "Track-A features defined")
''')

code(r'''
# 3.4 Track-B features (trend / regime / market context) and the full feature table
FEATS_B = ["sma20_gap", "sma50_gap", "sma100_gap", "sma200_gap", "donch_pos", "tsmom30", "tsmom90", "dd90", "rv20",
           "rv_ratio", "atr_pct", "rsi14", "volume_z20", "dist_down", "bos_up",
           "spx_sma50_gap", "spx_ret5", "spx_rv20", "rel30_cost_spx"]
def add_labels(d, horizon=1):
    """Track-A label return Close[t+h]/Close[t]-1 and its EXPLICIT outcome date (the session t+h)."""
    d = d.copy(); d["fwd_ret"] = d.Close.shift(-horizon) / d.Close - 1
    d["outcome_date"] = pd.Series(d.index, index=d.index).shift(-horizon); return d

def add_trend_market(d, spx_close):
    c = d.Close
    for n in (20, 50, 100, 200): d[f"sma{n}_gap"] = c / c.rolling(n).mean() - 1
    hi20, lo20 = d.High.rolling(20).max(), d.Low.rolling(20).min()
    d["donch_pos"] = (c - lo20) / (hi20 - lo20).replace(0, np.nan)      # 0 = at 20-day low, 1 = at 20-day high
    d["tsmom30"], d["tsmom90"] = c / c.shift(30) - 1, c / c.shift(90) - 1
    d["dd90"] = c / c.rolling(90).max() - 1
    lr = np.log(c).diff()
    d["rv20"] = lr.rolling(20).std() * np.sqrt(ANN)                    # annualised with sqrt(252) trading days
    d["rv_ratio"] = lr.rolling(10).std() / lr.rolling(60).std()
    sc = spx_close.reindex(d.index); assert sc.notna().all()
    d["spx_sma50_gap"] = sc / sc.rolling(50).mean() - 1
    d["spx_ret5"] = sc / sc.shift(5) - 1
    d["spx_rv20"] = np.log(sc).diff().rolling(20).std() * np.sqrt(ANN)
    d["rel30_cost_spx"] = (c / c.shift(30)) / (sc / sc.shift(30)) - 1
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS_A + FEATS_B)

d = add_trend_market(add_labels(build_features(raw), 1), spx.Close)
print(f"feature matrix: {d.index.min().date()} → {d.index.max().date()} | {len(d):,} sessions × {len(FEATS_A)} + {len(FEATS_B)} features"
      f" | first {len(raw) - len(d)} sessions dropped as indicator warm-up (e.g. 200-day average)")
''')

code(r'''
# 3.5 Proofs: (a) identical to the production pipeline, (b) causal (no look-ahead)
_, d_prod, _ = cp.load()
cols = sorted(set(FEATS_A + FEATS_B))
same = d.index.equals(d_prod.index) and np.allclose(d[cols].values, d_prod[cols].values, rtol=0, atol=0, equal_nan=True)
check("notebook features == production pipeline features (bit-identical)", same, f"{len(d):,} rows × {len(cols)} features")

rng_ = np.random.default_rng(7); worst = 0.0
cut_dates = d.index[rng_.choice(len(d) - 400, 20, replace=False) + 300]
for t in cut_dates:                      # rebuild using data that STOPS at t: features at t must not change
    dt_ = add_trend_market(build_features(raw.loc[:t]), spx.Close.loc[:t])
    worst = max(worst, float(np.nanmax(np.abs(dt_.loc[t, cols].astype(float).values - d.loc[t, cols].astype(float).values))))
check("causality: features at t unchanged when future data is removed (20 random dates)", worst == 0.0, f"max |diff| = {worst}")
''')

code(r'''
# 3.6 Feature dictionary (formula, family, lookback)
FEATURE_DOC = {
 "ret1": ("BASE_CORE", "Close_t / Close_{t-1} - 1", 1), "ret5": ("BASE_CORE", "Close_t / Close_{t-5} - 1", 5),
 "atr_pct": ("BASE_CORE", "ATR14 / Close; ATR = 14-day mean of the true range", 14),
 "rsi14": ("BASE_CORE", "100 - 100/(1 + mean gain14 / mean loss14)", 14),
 "sma_ratio": ("BASE_CORE", "Close / SMA20 - 1", 20), "vol_chg": ("BASE_CORE", "Volume / mean(Volume,20) - 1", 20),
 "mr_z20": ("MR", "(ln C - mean20(ln C)) / std20(ln C)", 20), "mr_z40": ("MR", "(ln C - mean40) / std40", 40),
 "mr_ma_gap_5_40": ("MR", "(mean5(ln C) - mean40(ln C)) / std40", 40), "mr_signal": ("MR", "+1 if mr_z40<=-1, -1 if >=+1, else 0", 40),
 "log_ret1": ("TECH", "ln(C_t/C_{t-1})", 1), "log_ret5": ("TECH", "ln(C_t/C_{t-5})", 5), "log_ret10": ("TECH", "ln(C_t/C_{t-10})", 10),
 "volatility10": ("TECH", "std10(log_ret1)", 10), "volatility20": ("TECH", "std20(log_ret1)", 20),
 "volume_ratio20": ("TECH", "Volume / mean20(Volume)", 20), "volume_z20": ("TECH", "(Volume - mean20)/std20", 20),
 "macd_pct": ("TECH", "(EMA12 - EMA26) / Close", 26), "macd_signal_gap_pct": ("TECH", "(MACD - EMA9(MACD)) / Close", 35),
 "bb_z20": ("TECH", "(Close - SMA20) / std20(Close)", 20), "range_pct": ("TECH", "(High - Low) / Close", 1),
 "close_location": ("TECH", "(Close - Low)/(High - Low), clipped to [0,1]", 1),
 "momentum10": ("TECH", "C_t/C_{t-10} - 1", 10), "momentum20": ("TECH", "C_t/C_{t-20} - 1", 20),
 "bandwidth": ("AMD", "(10d high - 10d low)/mid, using days t-10..t-1", 10),
 "acc": ("AMD", "1 if bandwidth < 40th percentile of last 90 days (accumulation)", 100),
 "sweep_down": ("AMD", "Low < 10d low AND Close > 10d low (false breakdown)", 10),
 "sweep_up": ("AMD", "High > 10d high AND Close < 10d high (false breakout)", 10),
 "amd_bull": ("AMD", "acc AND sweep_down", 100), "amd_bear": ("AMD", "acc AND sweep_up", 100),
 "dist_up": ("AMD", "amd_bull in last 4 days AND Close > range mid", 104), "dist_down": ("AMD", "amd_bear in last 4 days AND Close < range mid", 104),
 "days_since_sweep": ("AMD", "sessions since last sweep, capped at 30", 30), "sweep_size": ("AMD", "sweep depth / ATR14", 14),
 "bos_up": ("ICT", "Close crosses above last confirmed swing high", 7), "bos_down": ("ICT", "Close crosses below last confirmed swing low", 7),
 "mss_up": ("ICT", "bos_up while prior structure was bearish", 7), "mss_down": ("ICT", "bos_down while prior structure was bullish", 7),
 "liq_prev_low": ("ICT", "Low < yesterday's low AND Close > it (liquidity grab)", 2),
 "liq_prev_high": ("ICT", "High > yesterday's high AND Close < it", 2),
 "liq_wk_low": ("ICT", "grab of the 7-session low", 8), "liq_wk_high": ("ICT", "grab of the 7-session high", 8),
 "fvg_bull": ("ICT", "Low_t > High_{t-2} (bullish fair-value gap)", 3), "fvg_bear": ("ICT", "High_t < Low_{t-2}", 3),
 "ob_bull": ("ICT", "ret1 > 1.5·ATR% after a down candle (order block)", 15), "ob_bear": ("ICT", "ret1 < -1.5·ATR% after an up candle", 15),
 "pd_pos": ("ICT", "(Close - swing low)/(swing high - swing low), clipped [-0.5,1.5]", 7),
 "sma20_gap": ("TREND", "Close/SMA20 - 1", 20), "sma50_gap": ("TREND", "Close/SMA50 - 1", 50),
 "sma100_gap": ("TREND", "Close/SMA100 - 1", 100), "sma200_gap": ("TREND", "Close/SMA200 - 1", 200),
 "donch_pos": ("TREND", "(Close - 20d low)/(20d high - 20d low)", 20), "tsmom30": ("TREND", "C_t/C_{t-30} - 1", 30),
 "tsmom90": ("TREND", "C_t/C_{t-90} - 1", 90), "dd90": ("TREND", "Close / 90d max - 1", 90),
 "rv20": ("TREND", "std20(ln returns)·sqrt(252)", 20), "rv_ratio": ("TREND", "std10 / std60 of ln returns", 60),
 "spx_sma50_gap": ("MARKET", "SPX/SMA50(SPX) - 1", 50), "spx_ret5": ("MARKET", "SPX_t/SPX_{t-5} - 1", 5),
 "spx_rv20": ("MARKET", "std20(ln SPX returns)·sqrt(252)", 20), "rel30_cost_spx": ("MARKET", "30d COST return / 30d SPX return - 1", 30)}
doc = pd.DataFrame([{"feature": f, "family": FEATURE_DOC[f][0], "formula (data <= t only)": FEATURE_DOC[f][1],
                     "lookback (sessions)": FEATURE_DOC[f][2], "used by": ("A" if f in FEATS_A else "") + ("B" if f in FEATS_B else ""),
                     "mean": d[f].mean(), "std": d[f].std()} for f in dict.fromkeys(FEATS_A + FEATS_B)])
check("every feature is documented", len(doc) == len(set(FEATS_A + FEATS_B)) == 61, f"{len(doc)} unique features")
with pd.option_context("display.max_rows", 100, "display.max_colwidth", 80): display(doc.round(4))
''')

md(r'''
**Why the ICT pivot is causal.** A swing high on day *t−K* is the highest high among days *t−2K … t*, so it can only be **confirmed on day *t***, K = 3 sessions later. The code therefore shifts the pivot flag by K before use (`is_sh.shift(K)`). A naive centred rolling window would use the next three days' prices, which is a classic look-ahead bug in trading research, and the causality test above would catch it.

**Note on counts.** Track A uses 47 features and Track B 19. Five of them (`atr_pct`, `rsi14`, `volume_z20`, `dist_down`, `bos_up`) are shared, giving 61 unique features in total.
''')

# ===================================================================================== PART 4
md(r'''
---
# Part 4 — Targets, labels, experimental design and leakage control

## 4.1 The three prediction targets
| Target | Used by | Definition | Outcome known on |
|---|---|---|---|
| **3-class next-day move** | Track A | $r_{t}=C_{t+1}/C_t-1$. **BUY** if $r_t>\theta$, **SELL** if $r_t<-\theta$, otherwise **HOLD** | session $t+1$ |
| **Binary H-day direction** | Track B | $y_t=\mathbb{1}[O_{t+1+H}/O_{t+1}-1>0]$, measured from the *next open*, where the trade actually fills | session $t+1+H$ |
| **20-day crash risk** | v2 overlays | $y_t=\mathbb{1}[O_{t+21}/O_{t+1}-1<-5\%]$ | session $t+21$ |

**The dead-zone θ (Track A).** $\theta = 0.5 \times \text{std}(r)$, computed **only on the training rows of each refit**. Small moves, which are mostly noise, become HOLD. The model is then asked to recognise *meaningful* moves only.

## 4.2 Leakage control: purging
A label is **not** known at its decision date. It is known at its **outcome date**. A training row is therefore *eligible* for a model that starts predicting at boundary $B$ only if

$$\text{decision}_t < B \quad\text{and}\quad \text{outcome}_t < B .$$

Without this rule, the last training labels before $B$ would contain prices from *after* $B$. That is small but real leakage, and it was found and fixed in the original QNT notebook audit.

The same rule applies **inside** every training set. The early-stopping split takes the last 15% of eligible rows as validation, and the fit rows must have outcomes before the first validation date.
''')

code(r'''
# 4.3 Implementation of the windowing, purging and labelling helpers
def make_windows(X, lb):
    """Flatten the last `lb` feature vectors into one input row (lookback window ending at t)."""
    X = np.asarray(X, float); return np.stack([X[i - lb + 1:i + 1].ravel() for i in range(lb - 1, len(X))])
def windowed(d, features, lb):
    return make_windows(d[features].values, lb), d.index[lb - 1:], d.fwd_ret.values[lb - 1:], pd.DatetimeIndex(d.outcome_date.values[lb - 1:])
def eligible_before(idx, fwd, outcome, boundary):
    """Rows whose decision AND outcome are strictly before the boundary (purging)."""
    ok = (idx < boundary) & np.isfinite(fwd) & pd.notna(outcome) & (outcome < boundary); return np.where(ok)[0]
def purged_inner_split(pos, idx, outcome, frac=0.85):
    """Chronological 85/15 split for early stopping; fit rows must end before the first validation date."""
    cut = int(len(pos) * frac); va = pos[cut:]; v0 = idx[va[0]]
    return pos[:cut][np.asarray(outcome[pos[:cut]] < v0)], va
def theta_from(fwd, pos, mult=CONFIG["theta_mult"]): return float(mult * np.nanstd(fwd[pos]))
def labels_from(fwd, theta): return np.where(fwd > theta, 2, np.where(fwd < -theta, 0, 1))    # 0=SELL 1=HOLD 2=BUY

def target_B(d, H):
    fwd = d.Open.shift(-(1 + H)) / d.Open.shift(-1) - 1
    out = pd.Series(d.index, index=d.index).shift(-(1 + H))
    return fwd, (fwd > 0).astype(float).where(fwd.notna()), out
def rows_B(d, out, fwd, lo=None, hi_excl=None, outcome_before=None):
    m = fwd.notna() & out.notna()
    if lo is not None: m &= d.index >= lo
    if hi_excl is not None: m &= d.index < hi_excl
    if outcome_before is not None: m &= out < outcome_before
    return d.index[m]

# equivalence with the production module
q = cp.q
Xw, idx, fwd, out = windowed(d, FEATS_A, 5); Xq, iq, fq, oq = q.windowed(d_prod, q.ALL_FEATURES, 5)
check("windowing / labels identical to production", np.array_equal(Xw, Xq) and idx.equals(iq) and np.allclose(fwd, fq, equal_nan=True))
check("purge helper identical to production", np.array_equal(eligible_before(idx, fwd, out, VAL_START), q.eligible_before(iq, fq, oq, VAL_START)))
''')

code(r'''
# 4.4 Purging, shown on real dates
B = VAL_START
Xw, idx, fwd, out = windowed(d, FEATS_A, 20)
tr = eligible_before(idx, fwd, out, B)
naive = np.where((idx < B) & np.isfinite(fwd))[0]
print(f"Boundary B = {B.date()} (first validation decision)")
print(f"  last NAIVE training decision : {idx[naive[-1]].date()}  outcome {out[naive[-1]].date()}  <- outcome AFTER B = leakage")
print(f"  last PURGED training decision: {idx[tr[-1]].date()}  outcome {out[tr[-1]].date()}  <- outcome before B")
check("Track A: all training outcomes < boundary", bool((out[tr] < B).all()))
for H in (1, 3, 5):
    fB, yB, oB = target_B(d, H); trB = rows_B(d, oB, fB, hi_excl=B, outcome_before=B)
    check(f"Track B H={H}: all training outcomes < boundary", bool((oB[trB] < B).all()), f"last decision {trB.max().date()}, outcome {oB[trB].max().date()}")
fit, iva = purged_inner_split(tr, idx, out)
check("inner early-stopping split purged", bool((out[fit] < idx[iva[0]]).all()), f"fit {len(fit)} rows, inner-val {len(iva)} rows")
''')

code(r'''
# 4.5 Experimental timeline and class balance per window
fB1, yB1, _ = target_B(d, 1)
theta_sel = theta_from(fwd, tr)
def window_rows(a, b): return (d.index >= a) & (d.index <= b)
rows = []
for name, a, b in [("selection train", d.index.min(), pd.Timestamp("2011-12-31")), ("validation", VAL_START, pd.Timestamp("2015-12-31")),
                   ("confirmation", pd.Timestamp("2016-01-01"), pd.Timestamp("2020-12-31")),
                   ("FINAL TEST", pd.Timestamp("2021-01-01"), d.index.max())]:
    m = window_rows(a, b); r1 = d.fwd_ret[m].dropna(); lab = labels_from(r1.values, theta_sel)
    rows.append({"window": name, "from": a.date(), "to": b.date(), "sessions": int(m.sum()),
                 "A: SELL %": 100 * (lab == 0).mean(), "A: HOLD %": 100 * (lab == 1).mean(), "A: BUY %": 100 * (lab == 2).mean(),
                 "B (H=1): up %": 100 * yB1[m].mean()})
display(pd.DataFrame(rows).round(1))
print(f"θ used for this table = {theta_sel:.4f} (selection-train rows; each refit recomputes its own θ)")
''')

md(r'''
**Class balance matters.**
- With θ fixed by the training volatility, HOLD dominates every window, at about 60–70% of days. Raw accuracy is therefore misleading: a model that always says HOLD would look "accurate".
- For this reason every model is trained with **balanced class weights**, and the headline classification metric is **balanced accuracy**: the average recall over classes, where chance is 33.3% for Track A and 50% for Track B. **All accuracy-type metrics in this notebook are shown as percentages.**
''')

# ===================================================================================== PART 5
md(r'''
---
# Part 5 — Model architectures

## 5.1 Track A: the multilayer perceptron (deep-learning core)
**Input.** The last *L* sessions of the 47 features (the lookback window), flattened into one vector of $47L$ numbers. The frozen *L* = 20 gives 940 inputs.

**Preprocessing.** A `RobustScaler` subtracts the median and divides by the inter-quartile range. It is fitted **only on the fit rows** of each refit. It is robust to the fat tails seen in Part 2.

**Architecture** (sizes scale with the input):

$$h_1=\text{clip}\big(\text{round}(\tfrac{2}{3}n_{in}+3),\,16,\,64\big),\qquad h_2=\max(8,\lfloor h_1/2\rfloor)$$

$$\text{Input}(n_{in})\rightarrow \text{Dense}(h_1,\text{ReLU},\,L_2)\rightarrow\text{Dropout}(p)\rightarrow\text{Dense}(h_2,\text{ReLU})\rightarrow\text{Dense}(3,\text{softmax})$$

**Training.**
- **Loss:** sparse categorical cross-entropy weighted by **balanced class weights**, $w_c=\frac{N}{3N_c}$, so rare SELL and BUY days count as much as HOLD days.
- **Optimiser:** Adam with learning rate $\eta$, batch size 64, at most 100 epochs.
- **Early stopping:** patience 10 on the *purged inner* validation loss, restoring the best weights. It **never** uses the validation or test windows.

**Ensemble.** 5 networks with seeds 42–46 are trained, and their softmax probabilities are averaged. This reduces the run-to-run variance of a single network.
''')

code(r'''
# 5.2 Model builder (identical to the production MLP) and the frozen architecture
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
def build_model(n_in, dropout=0.3, l2=1e-3, lr=1e-3):
    h1 = int(np.clip(round(2 / 3 * n_in + 3), 16, 64)); h2 = max(8, h1 // 2)
    m = keras.Sequential([layers.Input(shape=(n_in,)),
                          layers.Dense(h1, activation="relu", kernel_regularizer=regularizers.l2(l2)),
                          layers.Dropout(dropout), layers.Dense(h2, activation="relu"), layers.Dense(3, activation="softmax")])
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
def class_weights(y):
    from sklearn.utils.class_weight import compute_class_weight
    c = np.unique(y); return {int(k): float(w) for k, w in zip(c, compute_class_weight("balanced", classes=c, y=y))}

CFG_A = json.load(open(os.path.join(FROZEN, "config_A.json")))
n_in = CFG_A["lookback"] * len(FEATS_A)
mdl = build_model(n_in, CFG_A["dropout"], CFG_A["l2"], CFG_A["lr"])
print(f"Frozen Track-A config: lookback={CFG_A['lookback']}, dropout={CFG_A['dropout']}, L2={CFG_A['l2']}, lr={CFG_A['lr']}  →  n_in={n_in}")
mdl.summary()
''')

md(r'''
## 5.3 Track B: classical machine-learning classifiers
Each model receives the 19 Track-B features of day *t*, with no lookback window, and outputs $P(\text{up})$.

**1. Logistic regression** (with standardisation).
$$P(\text{up}\mid x)=\sigma(\beta_0+\beta^\top x),\qquad \sigma(z)=\tfrac{1}{1+e^{-z}}$$
- It is fitted by minimising class-balanced log-loss with an $L_2$ penalty $\tfrac{1}{2C}\lVert\beta\rVert^2$; a small *C* means a strong penalty.
- It is linear, interpretable and hard to overfit, so it is the "simplest credible model".

**2. Histogram gradient boosting (HGB).** This is the model selected for Track B. Boosting builds an **additive model of shallow trees**:
$$F_0(x)=\log\tfrac{p}{1-p},\qquad F_m(x)=F_{m-1}(x)+\nu\, h_m(x),\qquad m=1..M .$$
At each step *m*:
1. **Gradients.** For log-loss, the gradient of every training row is $g_i = p_i - y_i$ (predicted probability minus label) and the hessian is $h_i = p_i(1-p_i)$.
2. **Histograms.** Each feature is pre-binned into at most 255 quantile bins. Split search scans bins instead of raw values, which makes it fast and robust to outliers.
3. **Tree fit.** A tree of depth ≤ *D* is grown. Each split maximises the second-order gain $\tfrac{G_L^2}{H_L+\lambda}+\tfrac{G_R^2}{H_R+\lambda}-\tfrac{G^2}{H+\lambda}$, where *G* and *H* are summed gradients and hessians and $\lambda$ is the $L_2$ regularisation.
4. **Leaf values.** Each leaf gets the Newton step $-G/(H+\lambda)$, shrunk by the **learning rate** $\nu$.

Settings here: $\nu=0.05$, $M=200$ trees, $\lambda=1.0$, class-balanced sample weights, depth $D\in\{2,3\}$.
- **Depth 2**, the frozen choice, lets each tree model interactions between at most two features. It is a deliberately weak learner that limits overfitting on noisy financial data.

**3. Random forest.**
- It averages 300 deep, decorrelated trees, each grown on a bootstrap sample with √p features tried per split.
- `min_samples_leaf` ∈ {20, 50} controls smoothness.
- Class weights are balanced per bootstrap sample (`balanced_subsample`).
''')

code(r'''
# 5.4 Track-B model factory (identical settings to production)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
def make_model(kind, p):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p, class_weight="balanced", max_iter=2000))
    if kind == "HGB":
        return HistGradientBoostingClassifier(max_depth=p, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                              class_weight="balanced", random_state=SEED)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=p, max_features="sqrt",
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)
for k, p in (("LR", 0.1), ("HGB", 2), ("RF", 20)):
    print(f"{k:>3}: {make_model(k, p)}")
def plain_params(est):   # hyperparameter values only (estimator objects inside a Pipeline compare by identity)
    return {k: v for k, v in est.get_params(deep=True).items() if k != "steps" and not hasattr(v, "get_params")}
check("Track-B factory params identical to production",
      all(plain_params(make_model(k, p)) == plain_params(cp.make_model(k, p)) for k, p in (("LR", 0.1), ("HGB", 2), ("RF", 20))))
''')

# ===================================================================================== PART 6
md(r'''
---
# Part 6 — Hyperparameter tuning (validation 2012–2015 only)

## 6.1 Protocol
- **Training:** all labels whose outcome falls before 2012-01-01.
- **Scoring:** balanced accuracy on validation decisions from 2012-01-01 to 2015-12-31, with outcomes before 2016-01-01.
- **Track A:** a grid of 4 × 3 × 3 × 2 = 72 configurations (lookback, dropout, $L_2$, learning rate). The order is shuffled with `random.Random(0)` and the first **16 trials** are run, each with **3 seeds**. The trial with the best mean balanced accuracy is frozen.
- **Track B:** 3 horizons × 7 models = **21 configurations**. Ties go to the simpler model (LR < HGB < RF).
- **Nothing after 2015 influenced any choice.** The frozen configurations are written once to `cost_project/frozen/` and cannot be overwritten.

> **Selection bias.** Picking the best of many trials inflates its score; this is the "winner's curse". The validation score is therefore an **optimistic** estimate. The true test is the untouched windows (Parts 9 and 11).
''')

code(r'''
# 6.2 Track-B search, recomputed live and checked against the frozen record
def cls_B(y, p, train_y):
    from scipy.stats import binomtest
    from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                                 precision_score, recall_score)
    y = np.asarray(y, int); pr = (np.asarray(p) > CONFIG["p_threshold"]).astype(int); maj = int(np.mean(train_y) >= 0.5)
    k, n = int((pr == y).sum()), len(y); base = float(np.mean(y == maj))
    return {"n": n, "up_share": float(y.mean()), "accuracy": k / n, f"majority_baseline(train maj={maj})": base,
            "always_up_acc": float(y.mean()), "balanced_acc": float(balanced_accuracy_score(y, pr)),
            "macro_f1": float(f1_score(y, pr, average="macro", zero_division=0)),
            "prec_up": float(precision_score(y, pr, zero_division=0)), "rec_up": float(recall_score(y, pr, zero_division=0)),
            "prec_down": float(precision_score(y, pr, pos_label=0, zero_division=0)),
            "rec_down": float(recall_score(y, pr, pos_label=0, zero_division=0)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "pred_up_share": float(pr.mean()),
            "p_acc>majority": float(binomtest(k, n, min(max(base, 1e-9), 1 - 1e-9), alternative="greater").pvalue),
            "confusion[[TN,FP],[FN,TP]]": confusion_matrix(y, pr, labels=[0, 1]).tolist()}

t0 = time.time(); resB = []
GRID_B = [(H, k, p) for H in (1, 3, 5) for k, ps in (("LR", (0.01, 0.1, 1.0)), ("HGB", (2, 3)), ("RF", (20, 50))) for p in ps]
for H, kind, p in GRID_B:
    fB, yB, oB = target_B(d, H)
    trB = rows_B(d, oB, fB, hi_excl=VAL_START, outcome_before=VAL_START)
    vaB = rows_B(d, oB, fB, lo=VAL_START, outcome_before=VAL_END_EXCL)
    m = make_model(kind, p).fit(d.loc[trB, FEATS_B], yB[trB])
    resB.append({"H": H, "model": kind, "param": p, **cls_B(yB[vaB], m.predict_proba(d.loc[vaB, FEATS_B])[:, 1], yB[trB])})
searchB = pd.DataFrame(resB)
searchB["rank"] = searchB.model.map({"LR": 0, "HGB": 1, "RF": 2}); searchB["order"] = range(len(searchB))
searchB = searchB.sort_values(["balanced_acc", "rank", "order"], ascending=[False, True, True])
saved = pd.read_csv(os.path.join(RES, "B_validation_search.csv"))
CFG_B = json.load(open(os.path.join(FROZEN, "config_B.json")))
check("Track-B search reproduced exactly (21 configs)", np.allclose(searchB.balanced_acc.values, saved.balanced_acc.values, atol=1e-12),
      f"{time.time() - t0:.0f}s")
best = searchB.iloc[0]
check("re-selected Track-B config == frozen config", (int(best.H), best.model, best.param) == (CFG_B["H"], CFG_B["model"], CFG_B["param"]),
      f"H={CFG_B['H']} {CFG_B['model']}({CFG_B['param']})")
display(pct_cols(searchB[["H", "model", "param", "balanced_acc", "accuracy", "always_up_acc", "log_loss", "p_acc>majority"]].round(4),
                 ["balanced_acc", "accuracy", "always_up_acc"]).rename(columns={"balanced_acc": "balanced accuracy", "accuracy": "accuracy",
                 "always_up_acc": "always-up accuracy"}).reset_index(drop=True))
''')

code(r'''
# 6.3 Track-B search: chart (balanced accuracy per configuration)
sb = searchB.sort_values("balanced_acc"); lab = [f"H={h} {m}({p if m == 'LR' else int(p)})" for h, m, p in zip(sb.H, sb.model, sb.param)]
fig, ax = new_ax("Track B validation search: balanced accuracy (2012–2015)", None, (10, 6))
ax.hlines(range(len(sb)), 0.5, sb.balanced_acc, color=GRID, lw=2); ax.plot(sb.balanced_acc, range(len(sb)), "o", color=SINGLE, ms=8)
ax.axvline(0.5, color=INK2, lw=0.8, ls=":"); ax.text(0.5, len(sb) - 0.4, " chance = 50%", color=INK2, fontsize=9)
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_yticks(range(len(sb)), lab); ax.grid(axis="x", color=GRID, lw=0.6); ax.grid(axis="y", visible=False)
ax.annotate(f"selected: {pct(sb.balanced_acc.iloc[-1])}", (sb.balanced_acc.iloc[-1], len(sb) - 1), xytext=(8, 0),
            textcoords="offset points", va="center", fontsize=9, color=INK)
plt.tight_layout(); plt.show()
''')

code(r'''
# 6.4 Track-A search (16 trials × 3 seeds = 48 network trainings, ~20 min) - loaded from the official run
gridA = list(itertools.product(*CONFIG["mlp_grid"].values())); random.Random(CONFIG["mlp_grid_shuffle_seed"]).shuffle(gridA)
gridA = gridA[:CONFIG["mlp_trials"]]
searchA = pd.read_csv(os.path.join(RES, "A_validation_search.csv"))
tried = set(zip(searchA.lookback, searchA.dropout, searchA.l2, searchA.lr))
check("Track-A search artifact contains exactly the 16 protocol trials", tried == set(map(tuple, gridA)), "random.Random(0) order")
top = searchA.iloc[0]
check("frozen Track-A config == best trial of the search",
      (int(top.lookback), top.dropout, top.l2, top.lr) == (CFG_A["lookback"], CFG_A["dropout"], CFG_A["l2"], CFG_A["lr"]))
display(pct_cols(searchA.round(4), ["val_balanced_acc", "val_ba_std"]).rename(columns={"val_balanced_acc": "val balanced accuracy", "val_ba_std": "sd over seeds"}))
sa = searchA.sort_values("val_balanced_acc")
fig, ax = new_ax("Track A validation search: balanced accuracy, mean ± 1 sd over 3 seeds", None, (10, 6))
ax.errorbar(sa.val_balanced_acc, range(len(sa)), xerr=sa.val_ba_std, fmt="o", color=SINGLE, ms=7, ecolor=GRID, elinewidth=2)
ax.axvline(1 / 3, color=INK2, lw=0.8, ls=":"); ax.text(1 / 3, len(sa) - 0.4, " chance = 33.3%", color=INK2, fontsize=9)
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_yticks(range(len(sa)), [f"lb={int(a)} dr={b} L2={c} lr={e}" for a, b, c, e in zip(sa.lookback, sa.dropout, sa.l2, sa.lr)])
ax.grid(axis="x", color=GRID, lw=0.6); ax.grid(axis="y", visible=False); plt.tight_layout(); plt.show()
spread = searchA.val_balanced_acc.max() - searchA.val_balanced_acc.min()
print(f"all 16 trials lie in [{pct(searchA.val_balanced_acc.min())}, {pct(searchA.val_balanced_acc.max())}] (spread {100 * spread:.1f} pp); "
      f"the seed noise of one trial is ~{100 * searchA.val_ba_std.mean():.1f} pp.")
''')

md(r'''
**Tuning verdict (before any later data was seen).**
- **Track B** found a real-looking signal on validation. Gradient boosting with depth 2 at H = 1 reached 54.3% balanced accuracy, and accuracy beat the majority class with p ≈ 5·10⁻⁷. Being the best of 21, it is optimistic.
- **Track A** found **essentially no signal**. All 16 trials sit within about 0.02 of chance, which is similar to the seed noise. The protocol still carries Track A forward, because it is the project's original architecture, and an honest evaluation reports it either way.
''')

# ===================================================================================== PART 7
md(r'''
---
# Part 7 — Decision layer: agents, judge and execution simulator
The neural network only outputs probabilities. Turning them into **trades** is the job of a small multi-agent system, inherited unchanged from the original project.

## 7.1 Context passed to the agents
For every decision day *t*, the context holds:
- the network probabilities $p_{SELL},p_{HOLD},p_{BUY}$;
- **AMD bias:** bull if `amd_bull` or `dist_up`, bear if `amd_bear` or `dist_down`;
- **ICT bias:** bull if `mss_up` or `liq_wk_low` or (`fvg_bull` and `pd_pos` < 0.5); bear is the mirror image;
- **Mean-reversion bias:** bull if `mr_z40` ≤ −1, bear if ≥ +1;
- `rsi14`, `atr_pct`, and **extreme volatility**: `atr_pct` above the 95th percentile of `atr_pct` on that refit's training rows. It is recomputed each year with no look-ahead.

## 7.2 Agents (scores clipped to 0–100)
| Agent | Score |
|---|---|
| **BUY** | $100\,p_{BUY} + 15\cdot\text{AMD}_{bull} + 10\cdot\text{ICT}_{bull} + 8\cdot\text{MR}_{bull} - 15\cdot[\text{RSI}>75] - 20\cdot\text{extreme vol}$ |
| **SELL** | $100\,p_{SELL} + 15\cdot\text{AMD}_{bear} + 10\cdot\text{ICT}_{bear} + 8\cdot\text{MR}_{bear} - 15\cdot[\text{RSI}<25]$ |
| **HOLD** | $100\,p_{HOLD} + 15\cdot[\text{no AMD/ICT signal}] + 20\cdot\text{extreme vol}$ |

## 7.3 Judge
1. If the network's top probability is **below 0.40**, the answer is **HOLD**, because conviction is too low.
2. The candidate is the agent with the highest score.
3. **BUY is executed only if** there is cash, volatility is not extreme, there is **no** bearish AMD/ICT signal, **and** there is support: a bullish AMD/ICT signal *or* $p_{BUY}\ge 0.50$.
4. **SELL is executed only if** there is a position, there is no bullish AMD/ICT signal, and there is support: a bearish signal *or* $p_{SELL}\ge0.50$.
5. Otherwise the answer is **HOLD**.

The comparison modes are **NN**, which takes the network's argmax alone, and **AMD**, which uses the AMD flags alone.
''')

code(r'''
# 7.4 Agents and judge (verbatim logic; ATR_EXTREME read per decision row = per yearly refit)
PROB_ACT, MIN_TOP_PROB = 0.50, 0.40
def make_ctx(r, prow):
    return {"p": {"SELL": float(prow.p_sell), "HOLD": float(prow.p_hold), "BUY": float(prow.p_buy)},
            "amd_bull": bool(r.amd_bull or r.dist_up), "amd_bear": bool(r.amd_bear or r.dist_down),
            "ict_bull": bool(r.mss_up or r.liq_wk_low or (r.fvg_bull and r.pd_pos < 0.5)),
            "ict_bear": bool(r.mss_down or r.liq_wk_high or (r.fvg_bear and r.pd_pos > 0.5)),
            "mr_bull": bool(r.mr_z40 <= -1.0), "mr_bear": bool(r.mr_z40 >= 1.0),
            "rsi": float(r.rsi14), "atr": float(r.atr_pct), "extreme_vol": bool(r.atr_pct > float(prow.atr_extreme))}
def buy_agent(c):
    s = 100 * c["p"]["BUY"] + 15 * c["amd_bull"] + 10 * c["ict_bull"] + 8 * c["mr_bull"] - 15 * (c["rsi"] > 75) - 20 * c["extreme_vol"]
    return float(np.clip(s, 0, 100))
def sell_agent(c):
    s = 100 * c["p"]["SELL"] + 15 * c["amd_bear"] + 10 * c["ict_bear"] + 8 * c["mr_bear"] - 15 * (c["rsi"] < 25)
    return float(np.clip(s, 0, 100))
def hold_agent(c):
    quiet = not (c["amd_bull"] or c["amd_bear"] or c["ict_bull"] or c["ict_bear"])
    return float(np.clip(100 * c["p"]["HOLD"] + 15 * quiet + 20 * c["extreme_vol"], 0, 100))
def judge(c, b, s, h, cash, units):
    p = c["p"]
    if max(p.values()) < MIN_TOP_PROB: return "HOLD", "network conviction below 0.40"
    cand = max([("BUY", b), ("SELL", s), ("HOLD", h)], key=lambda x: x[1])[0]
    if cand == "BUY" and cash > 0 and not c["extreme_vol"] and not (c["amd_bear"] or c["ict_bear"]) \
            and (c["amd_bull"] or c["ict_bull"] or p["BUY"] >= PROB_ACT):
        return "BUY", "BUY case strongest, with support"
    if cand == "SELL" and units > 0 and not (c["amd_bull"] or c["ict_bull"]) \
            and (c["amd_bear"] or c["ict_bear"] or p["SELL"] >= PROB_ACT):
        return "SELL", "SELL case strongest, with support"
    return "HOLD", "rules not met, or HOLD case strongest"
def decide(mode, c, cash, units):
    p = c["p"]
    if mode == "NN":
        a = max(p, key=p.get); return ("BUY" if a == "BUY" and cash > 0 else "SELL" if a == "SELL" and units > 0 else "HOLD"), ""
    if mode == "AMD":
        return ("BUY" if c["amd_bull"] and cash > 0 else "SELL" if c["amd_bear"] and units > 0 else "HOLD"), ""
    return judge(c, buy_agent(c), sell_agent(c), hold_agent(c), cash, units)
print("agents and judge ready")
''')

md(r'''
## 7.5 Execution simulator (Track A)
These are the realistic execution rules:
- **Timing.** The decision is made at the close of day *t*. The order fills at the **open of t+1**. The notebook never trades at a price that was unknown when the decision was made.
- **Costs.** Every buy pays the open × (1 + 0.05% slippage), plus a 0.10% commission. Every sell receives the open × (1 − 0.05%), minus 0.10%.
- **Stop-loss.** stop % = clip(2 × ATR%, 3%, 20%) below the average entry price. If the next session's low touches the stop, the position is sold at min(open, stop). This is a **gap-through** rule: if the price opens below the stop, the fill is at the open, which is worse.
- **Position sizing.**
  - **2% risk** per trade: spend = cash × min(0.5, 2% / stop %).
  - With a typical COST stop of about 3–4%, one entry uses roughly 50% of cash.
  - Repeated BUY signals add to the position, a pyramiding rule from the original design.
- **Long or cash only**, with no leverage and no short selling.
- **Reporting.** The simulator records equity at each close, fees, slippage, turnover, the number of executions, the win rate and the liquidation value.

## 7.6 Weight simulator (Track B and v2)
- The input is a target weight $w_t\in[0,1]$.
- It rebalances at the next open only if the signal flips (in or out), or if $|w_t-w_{\text{current}}|>0.10$. This band avoids paying costs for tiny adjustments.
- Costs are the same as above.
- **Track-B rule:** $w_t=\mathbb{1}[P(\text{up})>0.5]\cdot\min(1,\,0.40/\text{rv20}_t)$.
''')

code(r'''
# 7.7 Simulators and performance metrics
def stop_pct(atr_pct): return float(np.clip(CONFIG["stop_atr_mult"] * atr_pct, *CONFIG["stop_clip"]))
def simulate(preds, d, mode="FULL"):
    cash, units, cost, entry, stop = INITIAL, 0.0, 0.0, 0.0, 0.0
    fees = slipc = turn = 0.0; eq, pnl, log = {}, [], []
    for dt, prow in preds.iterrows():
        pos = d.index.get_loc(dt)
        if pos + 1 >= len(d): break                          # no next session yet -> decision pending
        r, nxt = d.iloc[pos], d.iloc[pos + 1]
        if not eq: eq[dt] = cash + units * float(r.Close)
        c = make_ctx(r, prow); signal, why = decide(mode, c, cash, units)
        o, ex, qty, px = float(nxt.Open), "HOLD", 0.0, float(nxt.Open)
        if signal == "BUY" and cash > 0:
            sp = stop_pct(r.atr_pct); spend = cash * min(CONFIG["max_buy_frac"], CONFIG["risk_per_trade"] / sp)
            px = o * (1 + SLIP); qty = spend / (px * (1 + FEE))
            fees += qty * px * FEE; slipc += qty * o * SLIP; turn += spend
            entry = (entry * units + px * qty) / (units + qty); units += qty; cash -= spend; cost += spend
            stop = entry * (1 - sp); ex = "BUY"
        elif signal == "SELL" and units > 0:
            qty = units; px = o * (1 - SLIP); gross = units * px; proceeds = gross * (1 - FEE); pnl.append(proceeds - cost)
            fees += gross * FEE; slipc += units * o * SLIP; turn += gross; cash += proceeds; units, cost = 0.0, 0.0; ex = "SELL"
        if units > 0 and float(nxt.Low) <= stop:              # stop-loss, gap-through aware
            raw_px = min(o, stop); xp = raw_px * (1 - SLIP); gross = units * xp; proceeds = gross * (1 - FEE)
            pnl.append(proceeds - cost); fees += gross * FEE; slipc += units * raw_px * SLIP; turn += gross
            cash += proceeds; qty = units; units, cost = 0.0, 0.0; px = xp; ex = ex + "+STOP" if ex != "HOLD" else "STOP"
        eq[nxt.name] = cash + units * float(nxt.Close)
        log.append({"decision_date": dt, "fill_date": nxt.name, "signal": signal, "executed": ex, "p_sell": c["p"]["SELL"],
                    "p_hold": c["p"]["HOLD"], "p_buy": c["p"]["BUY"], "qty": qty, "price": px,
                    "stop": stop if units > 0 else np.nan, "cash": cash, "units": units, "equity": eq[nxt.name], "reason": why})
    eq, log = pd.Series(eq, dtype=float), pd.DataFrame(log)
    last = float(d.Close.loc[eq.index[-1]])
    summ = {"fees_usd": fees, "slippage_usd": slipc, "turnover_usd": turn, "open_units": units, "cash": cash,
            "liquidation_value": cash + units * last * (1 - SLIP) * (1 - FEE), "closed_trades": len(pnl),
            "win_rate_%": 100 * np.mean([x > 0 for x in pnl]) if pnl else np.nan,
            "executions": int((log.executed != "HOLD").sum()), "exposure_%": float(100 * (log.units > 0).mean())}
    return eq, log, summ

def simulate_w(w, px, band=CONFIG["rebalance_band"]):
    cash, units = INITIAL, 0.0; eq = {w.index[0]: INITIAL}; fees = slipc = turn = 0.0; n_tr = 0
    for t, tgt in w.items():
        pos = px.index.get_loc(t)
        if pos + 1 >= len(px): break
        o, cl, nxt = float(px.Open.iloc[pos + 1]), float(px.Close.iloc[pos + 1]), px.index[pos + 1]
        E = cash + units * o; cur = units * o / E if E > 0 else 0.0
        if ((tgt > 0) != (units > 0)) or abs(tgt - cur) > band:
            du = (tgt * E / o if tgt > 0 else 0.0) - units
            if du > 0:
                price = o * (1 + SLIP); du = min(du, cash / (price * (1 + FEE))); cash -= du * price * (1 + FEE); units += du
            else:
                qn = -du; price = o * (1 - SLIP); cash += qn * price * (1 - FEE); units -= qn
                if tgt == 0: units = 0.0
            fees += abs(du) * price * FEE; slipc += abs(du) * o * SLIP; turn += abs(du) * price; n_tr += 1
        eq[nxt] = cash + units * cl
    eq = pd.Series(eq)
    return eq, {"trades": n_tr, "fees_usd": fees, "slippage_usd": slipc, "turnover_usd": turn,
                "exposure_%": float(100 * (w.iloc[:len(eq) - 1] > 0).mean())}

def perf(eq):
    r = eq.pct_change().dropna(); yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"final_usd": float(eq.iloc[-1]), "return_%": float(100 * (eq.iloc[-1] / eq.iloc[0] - 1)),
            "cagr_%": float(100 * ((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1)),
            "max_dd_%": float(100 * (eq / eq.cummax() - 1).min()),
            "sharpe_ann252": float(r.mean() / r.std() * np.sqrt(ANN)) if r.std() > 0 else np.nan,
            "sortino": float(r.mean() / r[r < 0].std() * np.sqrt(ANN)) if (r < 0).any() else np.nan,
            "calmar": float(((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) / abs((eq / eq.cummax() - 1).min())) if (eq / eq.cummax() - 1).min() < 0 else np.nan,
            "ann_vol_%": float(100 * r.std() * np.sqrt(ANN))}
def buy_hold(eq_index, d):
    u = INITIAL / (float(d.Open.loc[eq_index[1]]) * (1 + SLIP) * (1 + FEE))   # same first fill as the strategy
    return pd.concat([pd.Series([INITIAL], index=[eq_index[0]]), u * d.Close.loc[eq_index[1:]]])
print("simulators ready")
''')

code(r'''
# 7.8 Unit tests of the execution rules on synthetic prices (hand-checkable numbers)
ix = pd.date_range("2030-01-01", periods=4, freq="B")
toy = pd.DataFrame({"Open": [100., 110, 120, 120], "High": [100., 110, 120, 120], "Low": [100., 110, 120, 120],
                    "Close": [105., 115, 120, 120]}, index=ix)
e, s = simulate_w(pd.Series(0.0, index=ix[:3]), toy); check("weight sim: always-cash keeps 1,000,000", bool((e == INITIAL).all()))
e, s = simulate_w(pd.Series(1.0, index=ix[:3]), toy); u = INITIAL / (110 * (1 + SLIP) * (1 + FEE))
check("weight sim: buys at NEXT open incl. slippage + fee", abs(e.iloc[1] - u * 115) < 1e-6 and s["trades"] == 1)
e, s = simulate_w(pd.Series([1.0, 0.0, 0.0], index=ix[:3]), toy)
check("weight sim: exit pays slippage + fee", abs(e.iloc[2] - u * 120 * (1 - SLIP) * (1 - FEE)) < 1e-6 and s["trades"] == 2)
e, s = simulate_w(pd.Series([1.0, 0.95, 0.95], index=ix[:3]), toy); check("weight sim: 0.10 band suppresses tiny rebalances", s["trades"] == 1)
# Track-A simulator: gap-through stop
toyA = pd.DataFrame({"Open": [100., 100, 80], "High": [101., 101, 81], "Low": [99., 99, 79], "Close": [100., 100, 80]},
                    index=pd.date_range("2030-01-01", periods=3, freq="B"))
for col in FEATS_A + ["amd_bull", "dist_up", "amd_bear", "dist_down", "mss_up", "liq_wk_low", "fvg_bull", "pd_pos", "mss_down",
                      "liq_wk_high", "fvg_bear", "mr_z40", "rsi14"]: toyA[col] = 0.0
toyA["atr_pct"], toyA["rsi14"], toyA["pd_pos"] = 0.01, 50.0, 0.5
pr = pd.DataFrame({"p_sell": [0.1, 0.4], "p_hold": [0.1, 0.4], "p_buy": [0.8, 0.2], "atr_extreme": [1.0, 1.0]}, index=toyA.index[:2])
e, log_, s = simulate(pr, toyA)
check("Track-A sim: BUY fills next open; gap below stop exits at the (worse) open", log_.executed.tolist() == ["BUY", "STOP"]
      and abs(log_.price.iloc[1] - 80 * (1 - SLIP)) < 1e-9, f"exit price {log_.price.iloc[1]:.4f}")
check("Track-A sim: 2% risk sizing with 3% minimum stop → spends min(50%, 2%/3%) = 50% of cash", abs(log_.cash.iloc[0] - INITIAL * 0.5) < 1e-6)
''')

# ===================================================================================== PART 8
md(r'''
---
# Part 8 — Walk-forward engine (yearly refits)
A production model is **retrained periodically**. This project uses a **yearly** schedule, so for every calendar year *Y* of the confirmation and test windows:

1. **Boundary** $B$ = 1 January of *Y*. Training uses every label with an outcome before *B*, which is the purge.
2. Everything learned is **recomputed on that training data only**:
   - θ (Track A dead-zone);
   - ATR_EXTREME (95th percentile of ATR%);
   - the RobustScaler;
   - the early-stopping split;
   - the 5-network ensemble, or the Track-B classifier.
3. The model predicts every session of year *Y*.
4. **Nothing is retuned.** The architecture and hyperparameters stay frozen from Part 6.

The predictions of all years are then joined, and **one continuous portfolio** runs through the whole window.
''')

code(r'''
# 8.1 Walk-forward functions
def fit_ensemble(Xw, y, fit, va, seeds, cfg, keep_history=False):
    sc = RobustScaler().fit(Xw[fit]); Xtr, Xva = sc.transform(Xw[fit]), sc.transform(Xw[va]); cw = class_weights(y[fit])
    models, hist = [], []
    for s in seeds:
        keras.backend.clear_session(); keras.utils.set_random_seed(s)
        m = build_model(Xtr.shape[1], **cfg)
        h = m.fit(Xtr, y[fit], validation_data=(Xva, y[va]), epochs=CONFIG["max_epochs"], batch_size=CONFIG["batch_size"],
                  class_weight=cw, verbose=0,
                  callbacks=[callbacks.EarlyStopping(patience=CONFIG["early_stopping_patience"], restore_best_weights=True)])
        models.append(m); hist.append(h.history)
    return sc, models, hist

def refit_A_year(Y, cfg=CFG_A, keep_history=False):
    lb = cfg["lookback"]; mc = {k: cfg[k] for k in ("dropout", "l2", "lr")}
    Xw, idx, fwd, out = windowed(d, FEATS_A, lb)
    B, E = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01"); te = np.where((idx >= B) & (idx < E))[0]
    tr = eligible_before(idx, fwd, out, B); theta = theta_from(fwd, tr); y = labels_from(fwd, theta)
    fit, iva = purged_inner_split(tr, idx, out)
    sc, models, hist = fit_ensemble(Xw, y, fit, iva, [SEED + s for s in range(CONFIG["ensemble_seeds"])], mc)
    P = np.mean([m.predict(sc.transform(Xw[te]), verbose=0) for m in models], axis=0)
    return pd.DataFrame(P, index=idx[te], columns=["p_sell", "p_hold", "p_buy"]), hist, theta

def run_B(cfg, years):
    H = cfg["H"]; fB, yB, oB = target_B(d, H); ps = []
    for Y in years:
        B, E = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01"); te = d.index[(d.index >= B) & (d.index < E)]
        trB = rows_B(d, oB, fB, hi_excl=B, outcome_before=B)
        m = make_model(cfg["model"], cfg["param"]).fit(d.loc[trB, FEATS_B], yB[trB])
        ps.append(pd.DataFrame({"p_up": m.predict_proba(d.loc[te, FEATS_B])[:, 1], "y": yB[te], "fwd": fB[te],
                                "train_up_share": float(yB[trB].mean())}, index=te))
    return pd.concat(ps)
print("walk-forward engine ready")
''')

code(r'''
# 8.2 Refit diagnostics of the official runs (what each yearly model was trained on)
S_conf = json.load(open(os.path.join(RES, "summary_confirm.json"))); S_hold = json.load(open(os.path.join(RES, "summary_holdout.json")))
ref = pd.DataFrame(S_conf["trackA"]["refits"] + S_hold["trackA"]["refits"]).set_index("year")
ref["SELL/HOLD/BUY share %"] = ref.class_counts_SHB.apply(lambda c: "/".join(f"{100 * x / sum(c):.0f}" for x in c))
ref["mean epochs"] = ref.epochs.apply(np.mean)
display(ref[["train_rows", "fit_rows", "inner_val_rows", "last_train_outcome", "theta", "atr_extreme", "SELL/HOLD/BUY share %", "mean epochs"]].round(4))
''')

md(r'''
## 8.3 Live reproduction of one neural-network refit, with training curves
To show the deep-learning stage is **real and reproducible**, the notebook **retrains the 2021 refit live**: 5 networks on every label with an outcome before 2021-01-01. It then compares the predictions with the official run and plots the learning curves.

Each curve shows what early stopping does. The training loss keeps falling, while the purged inner-validation loss stops improving after a few dozen epochs. Training stops 10 epochs later, and the best weights are restored. This is the guard against **overfitting**.

The training loss sits *above* the validation loss. That is expected: the training loss includes the dropout noise and the L2 penalty, while the validation loss is computed without either.
''')

code(r'''
t0 = time.time()
P21, hist21, theta21 = refit_A_year(2021)
official = pd.read_csv(os.path.join(RES, "A_holdout_predictions.csv"), index_col=0, parse_dates=True)
o21 = official.loc[P21.index, ["p_sell", "p_hold", "p_buy"]]
maxdiff = float(np.abs(P21.values - o21.values).max()); agree = float((P21.values.argmax(1) == o21.values.argmax(1)).mean())
print(f"retrained 5 networks in {time.time() - t0:.0f}s | θ = {theta21:.5f} (official {S_hold['trackA']['refits'][0]['theta']:.5f})")
check("2021 neural refit reproduces the official predictions", maxdiff < 1e-3 and agree > 0.99,
      f"max |Δp| = {maxdiff:.2e}, argmax agreement {100 * agree:.1f}%")
fig, axes = plt.subplots(1, len(hist21), figsize=(15, 3.2), sharey=True)
for i, (ax, h) in enumerate(zip(axes, hist21)):
    ax.plot(h["loss"], color=COL["Buy & Hold"], lw=2, label="training loss")
    ax.plot(h["val_loss"], color=COL["Track A"], lw=2, label="purged inner-validation loss")
    best_ep = int(np.argmin(h["val_loss"])); ax.axvline(best_ep, color=INK2, lw=0.8, ls=":")
    ax.set_title(f"seed {SEED + i}: best epoch {best_ep + 1}", fontsize=10, color=INK); ax.set_xlabel("epoch"); ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].set_ylabel("weighted cross-entropy"); axes[0].legend(loc="upper right", fontsize=8); plt.tight_layout(); plt.show()
''')

# ===================================================================================== PART 9
md(r'''
---
# Part 9 — Confirmation window 2016–2020 (report only)
The frozen configurations run on five unseen years with yearly refits. **Nothing is retuned here.** This window exists to check whether the validation results generalise before the final test is spent.
''')

code(r'''
# 9.1 Track B recomputed live; Track A predictions from the official run, both checked
pB_conf = run_B(CFG_B, range(2016, 2021))
offB = pd.read_csv(os.path.join(RES, "B_confirm_predictions.csv"), index_col=0, parse_dates=True)
check("Track-B confirmation predictions reproduced exactly", np.allclose(pB_conf.p_up.values, offB.p_up.values, atol=1e-12), f"{len(pB_conf)} decisions")
pA_conf = pd.read_csv(os.path.join(RES, "A_confirm_predictions.csv"), index_col=0, parse_dates=True)
eqA_conf, logA_conf, sA_conf = simulate(pA_conf, d, "FULL")
offEqA = pd.read_csv(os.path.join(RES, "A_confirm_equity.csv"), index_col=0, parse_dates=True)["FULL"]
check("Track-A confirmation portfolio reproduced exactly from its predictions", np.allclose(eqA_conf.values, offEqA.dropna().values, rtol=1e-12))
''')

code(r'''
# 9.2 Classification quality (both tracks)
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, confusion_matrix, precision_recall_fscore_support
def cls_A(p):
    p = p[p.label >= 0]; y = p.label.values.astype(int); P = p[["p_sell", "p_hold", "p_buy"]].values; pr = P.argmax(1)
    prec, rec, _, _ = precision_recall_fscore_support(y, pr, labels=[0, 1, 2], zero_division=0)
    act = pr != 1; ok = ((pr == 2) & (p.fwd_ret.values > 0)) | ((pr == 0) & (p.fwd_ret.values < 0))
    prior = np.bincount(y, minlength=3) / len(y)
    return {"decisions": len(y), "accuracy": pct((pr == y).mean()), "baseline accuracy (train-majority class)": pct((y == p.train_majority.values).mean()),
            "balanced accuracy": pct(balanced_accuracy_score(y, pr)), "chance (balanced)": pct(1 / 3),
            "macro F1": pct(f1_score(y, pr, average="macro", zero_division=0)),
            "precision SELL/HOLD/BUY": " / ".join(pct(x, 0) for x in prec), "recall SELL/HOLD/BUY": " / ".join(pct(x, 0) for x in rec),
            "log-loss": log_loss(y, np.clip(P, 1e-7, 1), labels=[0, 1, 2]),
            "log-loss of class prior": log_loss(y, np.tile(prior, (len(y), 1)), labels=[0, 1, 2]),
            "directional signals": int(act.sum()), "directional accuracy": pct(ok[act].mean())}, confusion_matrix(y, pr, labels=[0, 1, 2])
def cls_B_tab(p):
    lab = p.y.notna(); r = cls_B(p.y[lab], p.p_up[lab], (p.train_up_share[lab] >= 0.5).astype(int).values)
    return {"decisions": r["n"], "accuracy": pct(r["accuracy"]), "baseline accuracy (always up)": pct(r["always_up_acc"]),
            "balanced accuracy": pct(r["balanced_acc"]), "chance (balanced)": pct(0.5), "macro F1": pct(r["macro_f1"]),
            "precision up/down": f"{pct(r['prec_up'], 0)} / {pct(r['prec_down'], 0)}", "recall up/down": f"{pct(r['rec_up'], 0)} / {pct(r['rec_down'], 0)}",
            "log-loss": r["log_loss"], "Brier": r["brier"], "p(accuracy > baseline)": r["p_acc>majority"]}, np.array(r["confusion[[TN,FP],[FN,TP]]"])
cA, cmA = cls_A(pA_conf); cB, cmB = cls_B_tab(pB_conf)
display(pd.concat({"Track A — MLP 3-class": pd.Series(cA), "Track B — HGB up/down": pd.Series(cB)}, axis=1, sort=False).fillna("").astype(str))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
confusion_plot(cmA, ["SELL", "HOLD", "BUY"], "Track A confusion (2016–20)", axes[0]); confusion_plot(cmB, ["down", "up"], "Track B confusion (2016–20)", axes[1])
plt.tight_layout(); plt.show()
''')

code(r'''
# 9.3 Portfolio comparison on the confirmation window
def strategy_set(pA, pB):
    eqA, logA, sA = simulate(pA, d, "FULL"); eqNN, _, sNN = simulate(pA, d, "NN"); eqAMD, _, sAMD = simulate(pA, d, "AMD")
    idx = pB.index; volw = (CONFIG["vol_target"] / d.rv20).clip(upper=1.0)
    wB = ((pB.p_up > CONFIG["p_threshold"]).astype(float) * volw.reindex(idx)).fillna(0.0)
    cc = d.Close; hi, lo = d.High.rolling(20).max().shift(1), d.Low.rolling(10).min().shift(1); don, posn = [], 0.0
    for t in d.index: posn = 1.0 if cc[t] > hi[t] else (0.0 if cc[t] < lo[t] else posn); don.append(posn)
    don = pd.Series(don, index=d.index)
    eqB, sB = simulate_w(wB, d); eqDon, sDon = simulate_w(don.reindex(idx), d)
    eqSMA, sSMA = simulate_w(((cc > cc.rolling(50).mean()).astype(float) * volw).reindex(idx), d)
    eqBH = buy_hold(eqA.index, d)
    E = {"Buy & Hold": eqBH, "Track A": eqA, "Track A (NN only)": eqNN, "Track A (AMD only)": eqAMD, "Track B": eqB,
         "Donchian 20/10": eqDon, "SMA50 vol-target": eqSMA}
    extra = {"Track A": sA, "Track A (NN only)": sNN, "Track A (AMD only)": sAMD, "Track B": sB, "Donchian 20/10": sDon, "SMA50 vol-target": sSMA}
    T = pd.DataFrame({k: {**perf(v), **{m: extra.get(k, {}).get(m, np.nan) for m in ("executions", "trades", "fees_usd", "slippage_usd", "exposure_%")}}
                      for k, v in E.items()}).T
    return E, T, logA, wB
E_conf, T_conf, _, _ = strategy_set(pA_conf, pB_conf)
display(T_conf.round(3))
plot_lines([(k, E_conf[k], COL[k]) for k in ("Buy & Hold", "Track A", "Track B", "Donchian 20/10", "SMA50 vol-target")],
           "Confirmation 2016–2020: portfolio value (USD millions)", "USD millions", scale=1e6, fmt="${:.2f}M")
check("confirmation Buy & Hold matches official", abs(T_conf.loc["Buy & Hold", "final_usd"] - S_conf["trackA"]["portfolio"]["Buy&Hold"]["final_usd"]) < 1e-4)
''')

md(r'''
## 9.4 Baseline tiers (comparison only, on the confirmation window)
Following the original project's tier structure, simple reference models run on the **same target** as Track B (next-open direction, H = 1) and the **same yearly refits**. The test window is never used.
- **Tier 0, naive rules:** always up; the majority class of the training data; yesterday's direction; RSI < 50 → up; close above its 50-day average → up.
- **Tier 1, classical ML:** logistic regression (C = 1), random forest (300 trees, min leaf 20) and gradient boosting (depth 3), all on the 19 Track-B features.

These baselines are **not** used to select anything. They show where the frozen models stand.
''')

code(r'''
fB1, yB1, oB1 = target_B(d, 1); conf_idx = d.index[(d.index >= "2016-01-01") & (d.index <= "2020-12-31")]
lab_idx = conf_idx[yB1.reindex(conf_idx).notna().values]; ytrue = yB1[lab_idx].astype(int).values
tiers = {}
def score(name, tier, pred, prob=None):
    tiers[name] = {"tier": tier, "accuracy": (pred == ytrue).mean(), "balanced accuracy": balanced_accuracy_score(ytrue, pred),
                   "predicted up %": 100 * pred.mean(), "log-loss": log_loss(ytrue, np.clip(prob, 1e-6, 1 - 1e-6)) if prob is not None else np.nan}
score("always up", 0, np.ones(len(ytrue), int))
maj = np.concatenate([np.full(((lab_idx >= f"{Y}-01-01") & (lab_idx < f"{Y + 1}-01-01")).sum(),
                              int(yB1[rows_B(d, oB1, fB1, hi_excl=pd.Timestamp(f"{Y}-01-01"), outcome_before=pd.Timestamp(f"{Y}-01-01"))].mean() >= 0.5))
                      for Y in range(2016, 2021)])
score("majority of training", 0, maj)
score("yesterday's direction", 0, (d.ret1.reindex(lab_idx) > 0).astype(int).values)
score("RSI14 < 50 → up", 0, (d.rsi14.reindex(lab_idx) < 50).astype(int).values)
score("Close > SMA50 → up", 0, (d.sma50_gap.reindex(lab_idx) > 0).astype(int).values)
for name, (k, p) in {"Logistic regression C=1": ("LR", 1.0), "Random forest leaf 20": ("RF", 20), "Gradient boosting depth 3": ("HGB", 3)}.items():
    pr_ = run_B({"H": 1, "model": k, "param": p}, range(2016, 2021)).p_up.reindex(lab_idx).values
    score(name, 1, (pr_ > 0.5).astype(int), pr_)
pf = pB_conf.p_up.reindex(lab_idx).values; score("FROZEN Track B: HGB depth 2", "frozen", (pf > 0.5).astype(int), pf)
display(pct_cols(pd.DataFrame(tiers).T, ["accuracy", "balanced accuracy"]).assign(**{"predicted up %": lambda x: x["predicted up %"].astype(float).map(lambda v: f"{v:.1f}%"), "log-loss": lambda x: x["log-loss"].astype(float).round(4)}))
''')

md(r'''
**Confirmation verdict.**
- **Track B's edge did not survive.** Its balanced accuracy fell to about 49%, and its accuracy dropped below "always up". With about 300 trades, costs consumed the strategy.
- **Track A** again shows no classification skill. It made +10.6%, while buy-and-hold made +166%.
- **No Tier-0 or Tier-1 baseline beats "always up" on accuracy.** This is a key finding about COST: next-day direction is unpredictable from these features, and the stock's drift dominates.
- Because of this, the protocol added a **version 2** step (Part 10) **before** the final test was opened.
''')

# ===================================================================================== PART 10
md(r'''
---
# Part 10 — Version 2: low-turnover designs and pre-registered selection
**Motivation.** The confirmation window showed that losses came from **leaving the market** and from **turnover**. Version 2 therefore tests five "stay mostly invested" designs. They were written down *before* any v2 number was computed (`AUDIT_NOTES.md` §6d).

| ID | Design | Weight rule |
|---|---|---|
| V1 | SMA200 filter | $w=1$ if Close > SMA200, else 0 |
| V2 | SMA200 half | $w=1$ if Close > SMA200, else 0.5 |
| V3 | Volatility target 25% | $w=\min(1,\,0.25/\text{rv20})$ |
| V4 | Crash-risk overlay (gradient boosting) | $w=1$ if $P(\text{20-day return}<-5\%)<0.5$, else 0.5 |
| V5 | Crash-risk overlay (logistic) | as V4, with logistic regression (C = 0.1) |

**Selection rule (fixed in advance).** A design qualifies only if, in **both** 2012–2015 and 2016–2020, its Sharpe ≥ buy-and-hold's **and** its maximum drawdown is smaller. Among qualifiers, the highest worst-period Sharpe wins. **If none qualifies, plain buy-and-hold is selected.**
''')

code(r'''
# 10.1 v2 selection, recomputed live and checked against the frozen record
RISK_H, RISK_THR = 20, -0.05
def target_risk(d):
    fwd = d.Open.shift(-(1 + RISK_H)) / d.Open.shift(-1) - 1; out = pd.Series(d.index, index=d.index).shift(-(1 + RISK_H))
    return fwd, (fwd < RISK_THR).astype(float).where(fwd.notna()), out
def risk_probs(kind, years):
    fR, yR, oR = target_risk(d); ps = []
    for Y in years:
        B = pd.Timestamp(f"{Y}-01-01"); te = d.index[(d.index >= B) & (d.index < pd.Timestamp(f"{Y + 1}-01-01"))]
        trR = rows_B(d, oR, fR, hi_excl=B, outcome_before=B)
        m = (make_model("HGB", 2) if kind == "HGB" else make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)))
        m.fit(d.loc[trR, FEATS_B], yR[trR]); ps.append(pd.DataFrame({"p_risk": m.predict_proba(d.loc[te, FEATS_B])[:, 1], "y": yR[te]}, index=te))
    return pd.concat(ps)
CANDS = ["V1 SMA200 filter", "V2 SMA200 half", "V3 Vol-target 25%", "V4 Risk overlay HGB", "V5 Risk overlay LR"]
def v2_weights(name, idx, probs):
    c = d.Close; above = c > c.rolling(200).mean()
    w = {"V1": above.astype(float), "V2": pd.Series(np.where(above, 1.0, 0.5), index=d.index),
         "V3": (0.25 / d.rv20).clip(upper=1.0)}.get(name[:2])
    if w is None: w = pd.Series(np.where(probs[name].p_risk < 0.5, 1.0, 0.5), index=probs[name].index)
    return w.reindex(idx).astype(float)
probs_sel = {CANDS[3]: risk_probs("HGB", range(2012, 2021)), CANDS[4]: risk_probs("LR", range(2012, 2021))}
rows = []
for sub, (a, b) in {"S1 2012-2015": (2012, 2015), "S2 2016-2020": (2016, 2020)}.items():
    idx_ = d.index[(d.index >= f"{a}-01-01") & (d.index <= f"{b}-12-31")]
    eqbh, sbh = simulate_w(pd.Series(1.0, index=idx_), d); rows.append({"sub": sub, "strategy": "Buy&Hold", **perf(eqbh), **sbh})
    for n in CANDS:
        e_, s_ = simulate_w(v2_weights(n, idx_, probs_sel), d); rows.append({"sub": sub, "strategy": n, **perf(e_), **s_})
v2t = pd.DataFrame(rows)
off = pd.read_csv(os.path.join(RES, "v2_selection_2012_2020.csv"))
check("v2 selection table reproduced exactly", np.allclose(v2t.sharpe_ann252.values, off.sharpe_ann252.values, atol=1e-12)
      and np.allclose(v2t["max_dd_%"].values, off["max_dd_%"].values, atol=1e-12))
qual = []
for n in CANDS:
    r_ = v2t[v2t.strategy == n].set_index("sub"); b_ = v2t[v2t.strategy == "Buy&Hold"].set_index("sub")
    ok_ = all(r_.loc[s, "sharpe_ann252"] >= b_.loc[s, "sharpe_ann252"] and r_.loc[s, "max_dd_%"] > b_.loc[s, "max_dd_%"] for s in r_.index)
    qual.append({"design": n, "qualifies": ok_, "worst-period Sharpe": r_.sharpe_ann252.min(),
                 "fails because": "" if ok_ else "; ".join(f"{s}: Sharpe {r_.loc[s, 'sharpe_ann252']:.3f} vs B&H {b_.loc[s, 'sharpe_ann252']:.3f}"
                                                         for s in r_.index if r_.loc[s, "sharpe_ann252"] < b_.loc[s, "sharpe_ann252"]) or "drawdown"})
qual = pd.DataFrame(qual); CFG_V2 = json.load(open(os.path.join(FROZEN, "config_v2.json")))
sel = qual[qual.qualifies].sort_values("worst-period Sharpe", ascending=False).design.iloc[0] if qual.qualifies.any() else "Buy&Hold"
check("re-applied rule selects the frozen v2 choice", sel == CFG_V2["selected"], sel)
display(v2t.pivot(index="strategy", columns="sub", values=["sharpe_ann252", "max_dd_%", "cagr_%", "trades"]).round(3)); display(qual.round(3))
''')

code(r'''
# 10.2 Each design relative to buy-and-hold: it qualifies only if BOTH markers are >= 0 in BOTH panels
piv = v2t.pivot(index="strategy", columns="sub", values=["sharpe_ann252", "max_dd_%"])
dS = piv["sharpe_ann252"].sub(piv["sharpe_ann252"].loc["Buy&Hold"]).drop("Buy&Hold").loc[CANDS]
dD = piv["max_dd_%"].sub(piv["max_dd_%"].loc["Buy&Hold"]).drop("Buy&Hold").loc[CANDS]
PCOL = {"S1 2012-2015": COL["Buy & Hold"], "S2 2016-2020": COL["Track A"]}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, D, ttl in ((axes[0], dS, "Sharpe minus buy-and-hold Sharpe"), (axes[1], dD, "max drawdown minus buy-and-hold's (pp, > 0 = smaller loss)")):
    for k_, (sub, c_) in enumerate(PCOL.items()):
        ax.plot(D[sub].values, np.arange(len(D)) + (k_ - 0.5) * 0.25, "o", color=c_, ms=8, label=sub)
    ax.axvline(0, color=INK2, lw=0.9); ax.set_title(ttl, color=INK, fontsize=10); ax.grid(axis="x", color=GRID, lw=0.6); ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(CANDS)), CANDS); axes[0].invert_yaxis(); axes[1].legend(loc="lower right")
fig.suptitle("v2 designs vs buy-and-hold (pre-registered rule: every marker must be ≥ 0)", x=0.01, ha="left", color=INK)
plt.tight_layout(); plt.show()
display((pd.concat({"Δ Sharpe": dS, "Δ max DD (pp)": dD}, axis=1)).round(3))
''')

md(r'''
**v2 verdict.**
- **No design qualified, so the pre-registered choice is plain buy-and-hold.**
- The closest was V3, the 25% volatility target. It had a smaller drawdown in both periods, but its 2012–2015 Sharpe of 1.300 was below buy-and-hold's 1.306.
- **The rule was not relaxed after seeing this**: relaxing it would turn the final test into a fishing exercise.
''')

# ===================================================================================== PART 11
md(r'''
---
# Part 11 — FINAL TEST: 2021-01-04 → 2026-11-20 (locked)
- **Lock.** The test ran **once**, through `cost_v2.py holdout`. That command wrote `cost_project/frozen/HOLDOUT_LOCK.json` *before* computing anything, and the production code refuses to run the test again.
- **What this section does.** It **reproduces** the official numbers from the frozen configurations, as a reproducibility proof. It does not re-evaluate, retune or reselect anything.
- **What was tested.** Track A (the headline, with NN-only and AMD-only for comparison), Track B, the v2 choice (buy-and-hold), and simple rules shown for context.
''')

code(r'''
# 11.1 Lock status and reproduction of the final-test predictions and portfolios
LOCK = json.load(open(os.path.join(FROZEN, "HOLDOUT_LOCK.json")))
print("holdout lock written:", LOCK["started"], "| data sha:", LOCK["data_sha"][:16], "…")
check("final test was run with the frozen configs", LOCK["config_A"]["lookback"] == CFG_A["lookback"] and LOCK["config_B"]["model"] == CFG_B["model"])
pB_hold = run_B(CFG_B, range(2021, d.index.max().year + 1))
offBh = pd.read_csv(os.path.join(RES, "B_holdout_predictions.csv"), index_col=0, parse_dates=True)
check("Track-B final-test predictions reproduced exactly", np.allclose(pB_hold.p_up.values, offBh.p_up.values, atol=1e-12), f"{len(pB_hold)} decisions")
pA_hold = official.copy()
E_hold, T_hold, logA_hold, wB_hold = strategy_set(pA_hold, pB_hold)
offA = pd.read_csv(os.path.join(RES, "A_holdout_equity.csv"), index_col=0, parse_dates=True)
check("Track-A final-test portfolio reproduced exactly", np.allclose(E_hold["Track A"].values, offA["FULL"].dropna().values, rtol=1e-12),
      f"final ${E_hold['Track A'].iloc[-1]:,.0f}")
check("Track-B final-test portfolio reproduced exactly", abs(T_hold.loc["Track B", "final_usd"] - S_hold["trackB"]["portfolio"]["Model"]["final_usd"]) < 1e-4)
''')

code(r'''
# 11.2 Headline results table (USD 1M start; fees + slippage included)
show = T_hold.loc[["Buy & Hold", "Track A", "Track A (NN only)", "Track A (AMD only)", "Track B", "Donchian 20/10", "SMA50 vol-target"]]
display(show.rename(columns={"final_usd": "final USD", "return_%": "return %", "cagr_%": "CAGR %", "max_dd_%": "max DD %",
                             "sharpe_ann252": "Sharpe", "ann_vol_%": "volatility %", "fees_usd": "fees USD", "slippage_usd": "slippage USD",
                             "exposure_%": "exposure %"}).round(3))
plot_lines([(k, E_hold[k], COL[k]) for k in ("Buy & Hold", "Track A", "Track B", "Donchian 20/10", "SMA50 vol-target")],
           "FINAL TEST 2021 → 2026-11-20: portfolio value (USD millions, hypothetical)", "USD millions", scale=1e6, fmt="${:.2f}M")
''')

code(r'''
# 11.3 Drawdowns - the dimension where Track A differs most from buy-and-hold
fig, ax = new_ax("FINAL TEST: drawdown from previous peak (%)", "%", (12, 4))
for k in ("Buy & Hold", "Track A", "Track B"):
    ddk = (E_hold[k] / E_hold[k].cummax() - 1) * 100
    ax.plot(ddk.index, ddk, color=COL[k], lw=1.6, label=f"{k}  (worst {ddk.min():.1f}% on {ddk.idxmin().date()})")
ax.legend(loc="lower left"); plt.tight_layout(); plt.show()
''')

code(r'''
# 11.4 Year-by-year returns of the main strategies (table)
yr = pd.DataFrame({k: E_hold[k].resample("YE").last().pct_change() * 100 for k in ("Buy & Hold", "Track A", "Track B")})
first = {k: (E_hold[k].resample("YE").last().iloc[0] / INITIAL - 1) * 100 for k in yr}
yr.iloc[0] = pd.Series(first); yr.index = yr.index.year
display(yr.round(2).rename_axis("year"))
won = yr.index[yr["Track A"] > yr["Buy & Hold"]].tolist()
print(f"Track A beat buy-and-hold in {len(won)} of {len(yr)} calendar years {won}; buy-and-hold was positive in {int((yr['Buy & Hold'] > 0).sum())} of them.")
''')

code(r'''
# 11.5 Classification quality on the final test
cAh, cmAh = cls_A(pA_hold); cBh, cmBh = cls_B_tab(pB_hold)
display(pd.concat({"Track A — MLP 3-class": pd.Series(cAh), "Track B — HGB up/down": pd.Series(cBh)}, axis=1, sort=False).fillna("").astype(str))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
confusion_plot(cmAh, ["SELL", "HOLD", "BUY"], "Track A confusion (final test)", axes[0]); confusion_plot(cmBh, ["down", "up"], "Track B confusion (final test)", axes[1])
plt.tight_layout(); plt.show()
''')

md(r'''
## 11.6 Is Track A's result luck? Shuffled-signal test
- The test keeps the model's probability vectors but **randomly reassigns them to dates**, 200 times. It then reruns the full agent, judge and simulator pipeline each time.
- If the real ordering beats almost all shuffles, the **timing** of the decisions carries information beyond the exposure and risk rules alone.
- The same seed as the official run is used, so the distribution is identical.
''')

code(r'''
t0 = time.time(); rng_s = np.random.default_rng(0); P_ = pA_hold[["p_sell", "p_hold", "p_buy"]].values; shuf = []
for _ in range(CONFIG["shuffle_runs"]):
    ps_ = pA_hold.copy(); ps_[["p_sell", "p_hold", "p_buy"]] = P_[rng_s.permutation(len(P_))]
    shuf.append(simulate(ps_, d, "FULL")[0].iloc[-1])
shuf = np.array(shuf); real = E_hold["Track A"].iloc[-1]; share = float((real > shuf).mean())
check("shuffle test reproduced (same share as the official run)", abs(share - S_hold["trackA"]["portfolio"]["shuffled_FULL"]["share_real_beats"]) < 1e-12,
      f"real beats {100 * share:.0f}% of shuffles, {time.time() - t0:.0f}s")
fig, ax = new_ax("Track A final value vs 200 date-shuffled versions of its own signals", "count", (11, 3.8))
ax.hist(shuf / 1e6, bins=30, color=SINGLE, alpha=0.8, edgecolor=SURFACE, lw=1.5)
ax.axvline(real / 1e6, color=COL["Track A"], lw=2.5); ax.annotate(f"actual ${real / 1e6:.2f}M (beats {100 * share:.0f}%)", (real / 1e6, ax.get_ylim()[1] * 0.9),
                                                             xytext=(-8, 0), textcoords="offset points", ha="right", color=INK)
ax.set_xlabel("final portfolio value, USD millions"); plt.tight_layout(); plt.show()
print(f"shuffle median ${np.median(shuf) / 1e6:.2f}M, 5–95% range ${np.percentile(shuf, 5) / 1e6:.2f}M – ${np.percentile(shuf, 95) / 1e6:.2f}M")
''')

code(r'''
# 11.7 Trade analytics of Track A (final test)
lg = logA_hold.copy(); ex = lg[lg.executed != "HOLD"]
holding = (lg.units > 0).astype(int); runs = holding.groupby((holding != holding.shift()).cumsum()).agg(["first", "size"])
hold_len = runs[runs["first"] == 1]["size"]
summary_trades = {"decisions": len(lg), "BUY executions": int(ex.executed.str.startswith("BUY").sum()),
                  "SELL executions": int((ex.executed == "SELL").sum()), "stop-loss exits": int(ex.executed.str.contains("STOP").sum()),
                  "share of days invested %": 100 * holding.mean(), "average holding period (sessions)": hold_len.mean(),
                  "longest holding period (sessions)": int(hold_len.max()),
                  "fees USD": T_hold.loc["Track A", "fees_usd"], "slippage USD": T_hold.loc["Track A", "slippage_usd"],
                  "judge reasons": lg.reason.value_counts().to_dict()}
display(pd.Series(summary_trades, name="Track A").to_frame())
display(Markdown("**Last 10 executions (decision at close → fill next open):**"))
display(ex.tail(10)[["decision_date", "fill_date", "signal", "executed", "p_sell", "p_hold", "p_buy", "qty", "price", "equity"]].round(3))
''')

md(r'''
## 11.8 Final-test verdict
- **Return.** No model beats buy-and-hold: +208.8% for buy-and-hold, against +82.3% for Track A and −20.2% for Track B.
- **Risk.**
  - Track A had **the smallest drawdown** among the active strategies: −12.4%, against −31.4% for buy-and-hold.
  - Its Sharpe ratio was slightly higher, 1.07 against 0.98.
  - It beat 96% of date-shuffled versions of its own signals.
- **Prediction.** Neither model has classification skill. Track A's accuracy is below the majority baseline, and its directional accuracy is about 48%.
- **Interpretation.**
  - Track A's risk profile comes mainly from **conservative sizing and stops**: it is invested about 41% of the time.
  - The shuffle result suggests some timing value, but it is a **single test, not corrected for multiple comparisons**.
  - The same design had a Sharpe of only 0.25 in 2016–2020.
  - So it is **a hypothesis to monitor in forward paper trading**, not an established edge.
''')

# ===================================================================================== PART 11b
md(r"""
---
# Part 11b — Review test: USD 1M, 1 October → 30 November 2026
**This is the simulation evaluated by the professor; its decisions are the content of `blockchain_ledger.json`.**

**Design (fixed before the run, `AUDIT_NOTES.md` §6l–6m):**
- **Fresh start:** USD 1,000,000 **in cash** on 1 Oct 2026, no position carried over. Everything before 1 Oct 2026 is training and validation.
- **Headline strategy = the pre-registered v2 selection (Part 10): Buy & Hold.** It was chosen on 2012–2020 data, before any test window was opened, because none of the five low-turnover designs beat it. Rule: target weight 1.0 → **buy with the full USD 1M at the first session (fill at the next open), then hold**. Costs: fee 0.10% + slippage 0.05%.
- **Models reported beside it, unchanged:** Track A (MLP + agents + judge) and Track B (gradient boosting), frozen hyperparameters (2012–2015), each **refit once** at $B$ = 2026-10-01 with exactly the walk-forward code of Part 8 (purging by outcome date, train-only scaler/θ/ATR threshold, purged inner early-stopping split). Each starts from the same USD 1M cash.
- **One shot:** `cost_project/cost_octnov.py run` wrote `frozen/OCTNOV_LOCK.json` before computing anything and refuses a second run; `cost_octnov.py v2log` writes the deterministic v2 decision log.
- **Data end 2026-11-20.** 37 sessions so far (the 20 Nov decision fills at the next open). The sessions of 23–30 Nov are **forward days**, appended only when real prices exist — nothing is invented.

**Caveat, stated openly.** Oct–Nov 2026 lies inside the 2021–2026 final test of Part 11, which had already been evaluated. No setting was chosen on it, so the window is out-of-sample for every decision the protocol made. The choice to *feature* the v2 strategy was made after seeing that Track A stayed in cash; it is justified only because v2 was selected in advance on 2012–2020, and all three results are shown side by side.
""")

code(r"""
# 11b.1 Lock, purging, and exact reproduction of all review-test portfolios
LOCK_R = json.load(open(os.path.join(FROZEN, "OCTNOV_LOCK.json"))); S_rev = json.load(open(os.path.join(RES, "octnov_summary.json")))
CFG_V2 = json.load(open(os.path.join(FROZEN, "config_v2.json")))
check("review test used the frozen configs",
      LOCK_R["configs"]["A"] == {k: CFG_A[k] for k in ("lookback", "dropout", "l2", "lr")} and
      LOCK_R["configs"]["B"] == {k: CFG_B[k] for k in ("H", "model", "param")}, str(LOCK_R["configs"]))
check("review-test training outcomes all end before 2026-10-01 (purged)",
      S_rev["refit_A"]["last_train_outcome"] < "2026-10-01" and S_rev["refit_B"]["last_train_outcome"] < "2026-10-01",
      f"A last outcome {S_rev['refit_A']['last_train_outcome']}, B last outcome {S_rev['refit_B']['last_train_outcome']}")
pA_rev = pd.read_csv(os.path.join(RES, "octnov_A_predictions.csv"), index_col=0, parse_dates=True)
pB_rev = pd.read_csv(os.path.join(RES, "octnov_B_predictions.csv"), index_col=0, parse_dates=True)
E_rev, T_rev, logA_rev, _ = strategy_set(pA_rev, pB_rev)
offR = pd.read_csv(os.path.join(RES, "octnov_equity.csv"), index_col=0, parse_dates=True)
check("review-test Track-A portfolio reproduced exactly", np.allclose(E_rev["Track A"].values, offR["Track A FULL"].dropna().values, rtol=1e-12),
      f"final ${E_rev['Track A'].iloc[-1]:,.0f}")
check("review-test Track-B portfolio reproduced exactly", abs(T_rev.loc["Track B", "final_usd"] - S_rev["portfolio"]["Track B"]["final_usd"]) < 1e-4)
# headline: pre-registered v2 selection, executed with the v2 simulator (target weight 1.0)
check("v2 selection is Buy&Hold (frozen before any test)", CFG_V2["selected"] == "Buy&Hold", CFG_V2["rule"])
eq_v2, s_v2 = simulate_w(pd.Series(1.0, index=pA_rev.index), d)
off_v2 = pd.read_csv(os.path.join(RES, "octnov_v2_equity.csv"), index_col=0, parse_dates=True).iloc[:, 0]
check("review-test v2 (headline) portfolio reproduced exactly", np.allclose(eq_v2.values, off_v2.values, rtol=1e-12),
      f"${INITIAL:,.0f} → ${eq_v2.iloc[-1]:,.0f}")
E_rev = {"v2 Buy & Hold (headline)": eq_v2, **E_rev}
T_rev.loc["v2 Buy & Hold (headline)"] = pd.Series({**perf(eq_v2), **s_v2})
print(f"refit at 2026-10-01: Track A {S_rev['refit_A']['train_rows']:,} training rows (fit {S_rev['refit_A']['fit_rows']:,} / "
      f"early-stop {S_rev['refit_A']['inner_val_rows']:,}), θ = {100 * S_rev['refit_A']['theta']:.2f}%, epochs {S_rev['refit_A']['epochs']}; "
      f"Track B {S_rev['refit_B']['train_rows']:,} training rows")
""")

code(r"""
# 11b.2 Results: USD 1M cash on 1 Oct 2026, costs included. CAGR is not meaningful over 7 weeks and is omitted.
cols = {"final_usd": "final USD", "return_%": "return %", "max_dd_%": "max DD %", "sharpe_ann252": "Sharpe (ann.)",
        "ann_vol_%": "volatility %", "trades": "trades", "fees_usd": "fees USD", "slippage_usd": "slippage USD", "exposure_%": "exposure %"}
order = ["v2 Buy & Hold (headline)", "Track A", "Track A (NN only)", "Track A (AMD only)", "Track B", "Donchian 20/10", "SMA50 vol-target"]
display(T_rev.loc[order, list(cols)].rename(columns=cols).astype(float).round(2))
COL["v2 Buy & Hold (headline)"] = COL["Buy & Hold"]
plot_lines([(k, E_rev[k], COL[k]) for k in ("v2 Buy & Hold (headline)", "Track A", "Track B", "Donchian 20/10")],
           "Review test 1 Oct → 20 Nov 2026: USD 1M cash at the start (USD thousands)", "USD thousands", scale=1e3, fmt="${:,.0f}k",
           pad_days=16, datefmt="%d %b")
""")

code(r"""
# 11b.3 Why Track A never bought: the network's daily probabilities (in %)
plot_lines([("P(HOLD)", pA_rev.p_hold, "#8a8984"), ("P(BUY)", pA_rev.p_buy, COL["Track B"]), ("P(SELL)", pA_rev.p_sell, COL["Track A"])],
           "Track A network probabilities per session, review test", "probability, %", scale=0.01, fmt="{:.0f}%", pad_days=16, datefmt="%d %b")
argm = pd.Series(pA_rev[["p_sell", "p_hold", "p_buy"]].values.argmax(1)).map({0: "SELL", 1: "HOLD", 2: "BUY"}).value_counts()
print(f"network vote per session: {argm.to_dict()} | P(BUY) {pct(pA_rev.p_buy.min())} – {pct(pA_rev.p_buy.max())} | "
      f"P(HOLD) {pct(pA_rev.p_hold.min())} – {pct(pA_rev.p_hold.max())}")
print("judge reasons:", logA_rev.reason.value_counts().to_dict())
sh_r = S_rev["portfolio"]["Track A FULL shuffled"]
print(f"shuffle test: {sh_r['runs']} date-shuffles, median ${sh_r['median_final_usd']:,.0f}; ties with the real run {pct(sh_r['share_real_ties'], 0)} "
      "(no session carries a BUY vote, so no ordering of them can trade)")
""")

code(r"""
# 11b.4 Classification quality on the review test (percentages; ~35 labelled decisions → very noisy)
cAr, cmAr = cls_A(pA_rev); cBr, cmBr = cls_B_tab(pB_rev)
display(pd.concat({"Track A — MLP 3-class": pd.Series(cAr), "Track B — HGB up/down": pd.Series(cBr)}, axis=1, sort=False).fillna("").astype(str))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
confusion_plot(cmAr, ["SELL", "HOLD", "BUY"], "Track A confusion (review test)", axes[0]); confusion_plot(cmBr, ["down", "up"], "Track B confusion (review test)", axes[1])
plt.tight_layout(); plt.show()
""")

md(r"""
**Review-test reading.**
- **Headline — v2 Buy & Hold: USD 1,000,000 → about USD 1,196,000 (+19.6%)**, one BUY of about 1,086 shares at the 2 Oct open (fees + slippage about USD 1.5k), worst dip −3.5%. COST rallied steadily through October–November.
- **Track B** was long on 28 of 37 sessions and made about **+14.7%** after 9 trades.
- **Track A stayed in cash and ended at exactly USD 1,000,000 (0.0%).** Starting from cash, HOLD means *stay in cash*; the refit network ranked HOLD most likely on all 37 sessions (P(BUY) at most 30%), so its judge never bought. In Parts 9 and 11 the same HOLD-heavy behaviour mostly *kept* positions opened earlier.
- **Accuracy over ~35 decisions carries little information**: one session moves it by about 3 percentage points.
- **Nothing was tuned or changed after seeing this window.** The headline is the strategy the protocol had already selected on 2012–2020.
""")

# ===================================================================================== PART 11c
md(r"""
---
# Part 11c — Naive momentum baselines: 5-day (and 1-day) momentum
**Status: comparison only, added after the review window had been seen.** These rules were *not* part of the pre-registered protocol and are never used to select anything. To avoid cherry-picking, they are evaluated on **every** window (validation, confirmation, final test, review), not only on October–November.

**Definition (5-day momentum, N = 5 trading sessions):**

$$m_t = \mathbb{1}\left[\frac{C_t}{C_{t-5}} - 1 > 0\right], \qquad w_t = m_t \in \{0, 1\}$$

- $C_t$ is the adjusted close of session $t$; $C_{t-5}$ is the close **exactly 5 trading sessions earlier** (not calendar days).
- At the close of $t$: if COST is higher than 5 sessions ago → be fully invested, otherwise → hold cash.
- The order is filled at the **next open** $O_{t+1}$, with the same fee 0.10% + slippage 0.05% and the same simulator (`simulate_w`) as Track B and v2. USD 1M cash at the start of every window.
- No parameter is fitted; N = 5 is fixed. The 1-day version (N = 1) is shown for reference.

**Leakage audit (11c.1)** — six executed checks:
1. the signal is exactly $C_t > C_{t-5}$ with a 5-session lag (it *is* a 5-day momentum rule);
2. **truncation test:** for 300 random dates, recomputing the signal from data *up to and including t only* gives the same value;
3. **future-poisoning test:** randomly distorting every price after 1 Oct 2026 leaves all signals up to 1 Oct unchanged;
4. **execution test:** an independent loop that buys/sells at $O_{t+1}$ reproduces the simulator's portfolio exactly;
5. the return each decision earns lies strictly **after** the decision date;
6. **what leakage would look like:** a rule that peeks one day ahead turns USD 1M into hundreds of millions — the honest rule is nowhere near that.
""")

code(r"""
# 11c.1 Leakage audit of the momentum rule
N_MOM = 5
mom = lambda close, n=N_MOM: (close / close.shift(n) - 1 > 0).astype(float)          # uses closes up to t only
sig5 = mom(d.Close)
lag = np.r_[np.full(N_MOM, np.nan), d.Close.values[:-N_MOM]]
check("momentum signal = 1[C_t > C_(t-5)] with a 5-session lag", np.array_equal(sig5.values[N_MOM:], (d.Close.values > lag)[N_MOM:].astype(float)))
rng_m = np.random.default_rng(0); sample = rng_m.choice(d.index[d.index >= "2012-01-01"], 300, replace=False)
check("truncation test: signal at t computed from data up to t only (300 dates)", all(mom(d.Close.loc[:t]).iloc[-1] == sig5[t] for t in sample))
t_cut = pd.Timestamp("2026-10-01"); poisoned = d.Close.copy(); after = poisoned.index > t_cut
poisoned[after] *= rng_m.uniform(0.5, 1.5, after.sum())
check("future-poisoning test: distorting prices after 1 Oct 2026 changes no earlier signal", mom(poisoned)[:t_cut].equals(sig5[:t_cut]))
idx_r = pA_rev.index; eq_m5, s_m5 = simulate_w(sig5.reindex(idx_r), d)
cash_, units_, vals_, trades_ = INITIAL, 0.0, [INITIAL], []
for t in idx_r:
    i = d.index.get_loc(t)
    if i + 1 >= len(d): break
    o_, c_n = d.Open.iloc[i + 1], d.Close.iloc[i + 1]
    if sig5[t] == 1 and units_ == 0:
        units_ = cash_ / (o_ * (1 + SLIP) * (1 + FEE)); cash_ = 0.0; trades_.append((t, d.index[i + 1], "BUY", o_))
    elif sig5[t] == 0 and units_ > 0:
        cash_ = units_ * o_ * (1 - SLIP) * (1 - FEE); units_ = 0.0; trades_.append((t, d.index[i + 1], "SELL", o_))
    vals_.append(cash_ + units_ * c_n)
check("execution test: independent next-open loop reproduces the simulator exactly", np.allclose(vals_, eq_m5.values, rtol=1e-12),
      f"review window ${vals_[-1]:,.0f}")
fB1m, yB1m, oB1m = target_B(d, 1); mm = oB1m.notna()
check("the return each decision earns lies strictly after the decision date", bool((oB1m[mm] > oB1m[mm].index.to_series()).all()))
peek = (d.Close.shift(-1) / d.Close - 1 > 0).astype(float)
eq_peek, _ = simulate_w(peek.reindex(d.index[(d.index >= "2021-01-01") & (d.index < d.index[-1])]), d)
print(f"leakage illustration (NOT a strategy): peeking at tomorrow's close, 2021-26 → ${eq_peek.iloc[-1]:,.0f}")
display(Markdown("**Review window: every 5-day-momentum execution (decision at the close → fill at the next open)**"))
display(pd.DataFrame([{"decision (close)": a.date(), "C(t-5)": round(float(d.Close.iloc[d.index.get_loc(a) - N_MOM]), 2),
                       "C(t)": round(float(d.Close[a]), 2), "5-day return": pct(float(d.Close[a] / d.Close.iloc[d.index.get_loc(a) - N_MOM] - 1)),
                       "action": k, "fill date": b.date(), "fill open": round(float(o), 2)} for a, b, k, o in trades_]))
""")

code(r"""
# 11c.2 Momentum vs buy-and-hold on every window (USD 1M cash at each start, costs included)
WIN = {"Validation 2012–15": ("2012-01-01", "2015-12-31"), "Confirmation 2016–20": ("2016-01-01", "2020-12-31"),
       "Final test 2021–26": ("2021-01-01", "2026-11-20"), "Review 1 Oct–20 Nov 2026": ("2026-10-01", "2026-11-20")}
rows_m = []
for n in (5, 1):
    sg = mom(d.Close, n)
    for wname, (a, b) in WIN.items():
        ix = d.index[(d.index >= a) & (d.index <= b)]
        e_, s_ = simulate_w(sg.reindex(ix), d); p_ = perf(e_); bh_ = perf(simulate_w(pd.Series(1.0, index=ix), d)[0])
        lab_ = yB1m.reindex(ix).notna(); yy_ = yB1m.reindex(ix)[lab_].astype(int); pr_ = sg.reindex(ix)[lab_].astype(int)
        rows_m.append({"rule": f"{n}-day momentum", "window": wname, "final USD": round(p_["final_usd"]), "return": pct(p_["return_%"] / 100),
                       "max DD": pct(p_["max_dd_%"] / 100), "Sharpe": round(p_["sharpe_ann252"], 2), "trades": s_["trades"],
                       "costs USD": round(s_["fees_usd"] + s_["slippage_usd"]), "exposure": pct(s_["exposure_%"] / 100),
                       "accuracy": pct((pr_ == yy_).mean()), "always-up accuracy": pct(yy_.mean()),
                       "buy & hold return": pct(bh_["return_%"] / 100), "buy & hold max DD": pct(bh_["max_dd_%"] / 100)})
MOM = pd.DataFrame(rows_m).set_index(["rule", "window"])
display(MOM)
E_rev["5-day momentum"] = eq_m5; COL["5-day momentum"] = "#008300"   # palette slot 6, same as dashboard
plot_lines([(k, E_rev[k], COL[k]) for k in ("v2 Buy & Hold (headline)", "5-day momentum", "Track B", "Track A")],
           "Review test 1 Oct → 20 Nov 2026 incl. 5-day momentum (USD thousands)", "USD thousands", scale=1e3, fmt="${:,.0f}k",
           pad_days=16, datefmt="%d %b")
""")

md(r"""
**Momentum reading.**
- **No leakage.** All six audit checks pass: the rule uses only closes up to $t$, trades at the next open, and is unaffected by any future price. It is a genuine 5-session momentum rule.
- **No forecasting skill.** Its accuracy (≈ 49–54%) is below "always up" in every window; it follows the trend loosely rather than predicting it.
- **It loses to buy-and-hold everywhere**, including the review window (≈ +14.9% vs +19.6%). Over the long windows costs dominate (200–280 trades), and in 2021–26 its worst drawdown (≈ −38%) was *deeper* than buy-and-hold's (−31%).
- **October–November flatters it:** COST rose almost every week, so the rule stayed invested ~89% of the time with only 5 trades. On the windows where it can be judged without hindsight it would have been rejected, so it **does not replace** the pre-registered headline.
- The 1-day version is worse on every window (it trades about 2.5× more).
""")

# ===================================================================================== PART 11d
md(r"""
---
# Part 11d — Model & strategy map: how everything fits together
This section puts every component of the project on one page.
- **① Data & features** feed the **② forecasting models** (Track A MLP, Track B gradient boosting, the rejected candidates).
- The models feed the **③ trading strategies** (Track A's agents + judge, Track B's volatility-targeted position, the v2 designs).
- Every strategy is judged against the **④ benchmarks** (buy & hold, simple rules, naive forecasts), on identical dates, costs and execution.

Nothing new is estimated here. The accuracies are recomputed from the prediction files already reproduced in Parts 9, 11 and 11b and are
`check()`-ed against those tables; returns come from the portfolios reproduced there. **Accuracy is always shown next to its naive
baseline** (train-majority class for Track A, "always up" for Track B and momentum), because beating the baseline is what would show skill.
""")

code(r"""
# 11d.1 Accuracy of every forecasting component on each out-of-sample window (all in %)
def acc_A(p):
    p = p[p.label >= 0]; y = p.label.values.astype(int); pr = p[["p_sell", "p_hold", "p_buy"]].values.argmax(1)
    return {"accuracy": (pr == y).mean(), "balanced accuracy": balanced_accuracy_score(y, pr),
            "naive baseline": (y == p.train_majority.values).mean(), "chance (balanced)": 1 / 3, "decisions": len(y)}
def acc_B(p):
    p = p[p.y.notna()]; y = p.y.astype(int).values; pr = (p.p_up > CONFIG["p_threshold"]).astype(int).values
    return {"accuracy": (pr == y).mean(), "balanced accuracy": balanced_accuracy_score(y, pr),
            "naive baseline": y.mean(), "chance (balanced)": 0.5, "decisions": len(y)}
def acc_mom(ix):
    lab = yB1m.reindex(ix).notna(); y = yB1m.reindex(ix)[lab].astype(int).values; pr = sig5.reindex(ix)[lab].astype(int).values
    return {"accuracy": (pr == y).mean(), "balanced accuracy": balanced_accuracy_score(y, pr),
            "naive baseline": y.mean(), "chance (balanced)": 0.5, "decisions": len(y)}

WINS = {"Confirmation 2016–20": (pA_conf, pB_conf), "Final test 2021–26": (pA_hold, pB_hold), "Review Oct–Nov 2026": (pA_rev, pB_rev)}
rows = []
for w, (pa, pb) in WINS.items():
    for name, r in (("Track A · MLP (3-class)", acc_A(pa)), ("Track B · gradient boosting (up/down)", acc_B(pb)),
                    ("5-day momentum (up/down call)", acc_mom(pb.index))):
        rows.append({"window": w, "model": name, **r, "beats baseline": "✔" if r["accuracy"] > r["naive baseline"] else "✘"})
ACC = pd.DataFrame(rows).set_index(["model", "window"]).sort_index(level=0, sort_remaining=False)
display(pct_cols(ACC, ["accuracy", "balanced accuracy", "naive baseline", "chance (balanced)"]))

# the map must agree with the official classification tables of Parts 9, 11 and 11b
check("map accuracies equal the Part 9 / 11 / 11b tables",
      all(pct(acc_A(pa)["accuracy"]) == c["accuracy"] and pct(acc_B(pb)["accuracy"]) == cb["accuracy"]
          for (pa, pb), c, cb in zip(WINS.values(), (cA, cAh, cAr), (cB, cBh, cBr))),
      " | ".join(f"{w}: A {c['accuracy']}, B {cb['accuracy']}" for w, c, cb in zip(WINS, (cA, cAh, cAr), (cB, cBh, cBr))))
VAL = searchB.groupby("model").balanced_acc.max()
check("map validation scores equal the frozen configurations",
      abs(VAL["HGB"] - CFG_B["val_balanced_acc"]) < 1e-12 and abs(searchA.val_balanced_acc.max() - CFG_A["val_balanced_acc"]) < 1e-12,
      f"Track A {pct(CFG_A['val_balanced_acc'])}, Track B {pct(CFG_B['val_balanced_acc'])}, LR {pct(VAL['LR'])}, RF {pct(VAL['RF'])}")
""")

code(r"""
# 11d.2 Strategy results on the final test and the review test (USD 1M cash at each start, costs included)
eq_m5_hold, _ = simulate_w(sig5.reindex(pB_hold.index), d)
STRAT = {"v2 Buy & Hold (headline)": (E_hold["Buy & Hold"], E_rev["v2 Buy & Hold (headline)"]),
         "Track A · agents + judge": (E_hold["Track A"], E_rev["Track A"]),
         "Track A · NN only": (E_hold["Track A (NN only)"], E_rev["Track A (NN only)"]),
         "Track A · AMD only": (E_hold["Track A (AMD only)"], E_rev["Track A (AMD only)"]),
         "Track B · vol-targeted": (E_hold["Track B"], E_rev["Track B"]),
         "5-day momentum": (eq_m5_hold, E_rev["5-day momentum"]),
         "Donchian 20/10": (E_hold["Donchian 20/10"], E_rev["Donchian 20/10"]),
         "SMA50 vol-target": (E_hold["SMA50 vol-target"], E_rev["SMA50 vol-target"])}
ROLE = {"v2 Buy & Hold (headline)": "benchmark · pre-registered headline", "Track A · agents + judge": "model strategy (main)",
        "Track A · NN only": "ablation", "Track A · AMD only": "ablation", "Track B · vol-targeted": "model strategy (second)",
        "5-day momentum": "rule · post-hoc comparison", "Donchian 20/10": "rule", "SMA50 vol-target": "rule"}
USES = {"Track A · agents + judge": "Track A MLP + AMD/ICT + ATR", "Track A · NN only": "Track A MLP", "Track A · AMD only": "AMD structure",
        "Track B · vol-targeted": "Track B model", "5-day momentum": "closes t, t−5"}
srows = []
for k, (eh, er) in STRAT.items():
    ph, pr_ = perf(eh), perf(er)
    srows.append({"strategy": k, "role": ROLE[k], "uses": USES.get(k, "prices only"),
                  "final test return": ph["return_%"] / 100, "final test max DD": ph["max_dd_%"] / 100, "final test Sharpe": round(ph["sharpe_ann252"], 2),
                  "review final USD": round(pr_["final_usd"]), "review return": pr_["return_%"] / 100})
SR = pd.DataFrame(srows).set_index("strategy")
display(pct_cols(SR, ["final test return", "final test max DD", "review return"]))
check("map: review headline equals the ledger's v2 result", abs(SR.loc["v2 Buy & Hold (headline)", "review final USD"] - round(eq_v2.iloc[-1])) < 1,
      f"${SR.loc['v2 Buy & Hold (headline)', 'review final USD']:,.0f}")
""")

code(r"""
# 11d.3 The project tree (values: final test 2021–26 | review test Oct–Nov 2026)
from matplotlib.patches import FancyBboxPatch, Rectangle
UP, DOWN, MUTE = "#0f7a52", "#a5281b", "#8a8984"
def ok_col(flag): return UP if flag else DOWN
aH, aR = acc_A(pA_hold), acc_A(pA_rev); bH, bR = acc_B(pB_hold), acc_B(pB_rev); mH, mR = acc_mom(pB_hold.index), acc_mom(pB_rev.index)
bh_h, bh_r = SR.loc["v2 Buy & Hold (headline)", "final test return"], SR.loc["v2 Buy & Hold (headline)", "review return"]
def acc_line(a, b): return (f"acc. {pct(a['accuracy'])} vs {pct(a['naive baseline'])} | {pct(b['accuracy'])} vs {pct(b['naive baseline'])}",
                            ok_col(a["accuracy"] > a["naive baseline"] and b["accuracy"] > b["naive baseline"]))
def ret_line(k):
    h, r = SR.loc[k, "final test return"], SR.loc[k, "review return"]
    return (f"return {h * 100:+.1f}% | {r * 100:+.1f}%", ok_col(h >= bh_h - 1e-12 and r >= bh_r - 1e-12) if k != "v2 Buy & Hold (headline)" else INK)

TREE = [
    ("① Data & features", "what the models see at the close of day t", [
        ("COST daily prices", f"{len(d):,} sessions, split/dividend-adjusted", None, COL["Buy & Hold"]),
        ("S&P 500 context", "4 market features (Track B)", None, COL["Buy & Hold"]),
        (f"Track A inputs · {len(FEATS_A)} features", f"× {CFG_A['lookback']}-day window = {CFG_A['lookback'] * len(FEATS_A):,} inputs", None, COL["Track A"]),
        (f"Track B inputs · {len(FEATS_B)} features", "trend, volatility, RSI, volume, market", None, COL["Track B"])]),
    ("② Forecasting models", "predict tomorrow · accuracy vs naive baseline", [
        ("Track A · MLP ensemble (chosen)", f"SELL/HOLD/BUY · 5 seeds · val. bal. {pct(CFG_A['val_balanced_acc'])}", acc_line(aH, aR), COL["Track A"]),
        ("Track B · boosting (chosen)", f"up/down · depth {CFG_B['param']} · val. bal. {pct(CFG_B['val_balanced_acc'])}", acc_line(bH, bR), COL["Track B"]),
        ("Logistic regression (rejected)", f"Track B candidate · val. bal. {pct(VAL['LR'])}", None, MUTE),
        ("Random forest (rejected)", f"Track B candidate · val. bal. {pct(VAL['RF'])}", None, MUTE),
        ("Crash-risk classifiers (v2)", "P(20-day return < −5%) · V4 / V5", None, MUTE)]),
    ("③ Trading strategies", "turn forecasts into positions", [
        ("Track A · agents + judge", "MLP + AMD/ICT + 2% risk, ATR stop", ret_line("Track A · agents + judge"), COL["Track A"]),
        ("  ↳ NN only (ablation)", "network argmax alone", ret_line("Track A · NN only"), COL["Track A (NN only)"] if "Track A (NN only)" in COL else MUTE),
        ("  ↳ AMD only (ablation)", "structure signal alone", ret_line("Track A · AMD only"), COL["Track A (AMD only)"] if "Track A (AMD only)" in COL else MUTE),
        ("Track B · vol-targeted long", "P(up) > 50%, w = min(1, 40%/vol20)", ret_line("Track B · vol-targeted"), COL["Track B"]),
        ("v2 designs V1–V5", "none qualified on 2012–2020 → Buy & Hold", None, MUTE)]),
    ("④ Benchmarks & selection", "the bar every strategy must clear", [
        ("Buy & Hold · HEADLINE", "pre-registered v2 selection", ret_line("v2 Buy & Hold (headline)"), COL["Buy & Hold"]),
        ("5-day momentum (post-hoc)", acc_line(mH, mR)[0], ret_line("5-day momentum"), COL["5-day momentum"]),
        ("Donchian 20/10", "breakout rule, no model", ret_line("Donchian 20/10"), COL["Donchian 20/10"]),
        ("SMA50 vol-target", "Track B sizing, no model", ret_line("SMA50 vol-target"), COL["SMA50 vol-target"]),
        ("Naive forecasts", f"majority {pct(aH['naive baseline'])} · always up {pct(bH['naive baseline'])}", None, MUTE)])]

fig, ax = plt.subplots(figsize=(17, 10.2)); ax.set_xlim(0, 100); ax.set_ylim(12, 100); ax.axis("off")
ax.add_patch(FancyBboxPatch((27, 92.5), 46, 6, boxstyle="round,pad=0.3,rounding_size=1.2", fc=INK, ec=INK))
ax.text(50, 96.6, "COST prediction bot", ha="center", va="center", color="white", fontsize=14, weight="bold")
ax.text(50, 94.0, "USD 1M · fee 0.10% + slippage 0.05% · decision at close, fill at next open", ha="center", va="center", color="#d6d5d0", fontsize=9)
ax.plot([50, 50], [92.2, 89.5], color=INK2, lw=1.5); ax.plot([12.5, 87.5], [89.5, 89.5], color=INK2, lw=1.5)
W_, H_, GAP = 23.5, 10.2, 1.6
for j, (head, sub, kids) in enumerate(TREE):
    cx = 12.5 + 25 * j; x0 = cx - W_ / 2
    ax.plot([cx, cx], [89.5, 87.2], color=INK2, lw=1.5)
    ax.add_patch(FancyBboxPatch((x0, 81.2), W_, 5.6, boxstyle="round,pad=0.2,rounding_size=0.9", fc="#eef3fa", ec="#9dbde6"))
    ax.text(cx, 85.0, head, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(cx, 82.6, sub, ha="center", va="center", fontsize=8, color=INK2)
    spine_x, y = x0 + 1.2, 79.6
    for title, line1, line2, colr in kids:
        top = y; bot = y - H_
        ax.add_patch(FancyBboxPatch((x0 + 2.6, bot), W_ - 2.6, H_, boxstyle="round,pad=0.15,rounding_size=0.7", fc="white", ec=GRID, lw=1))
        ax.add_patch(Rectangle((x0 + 2.6, bot + 0.3), 0.7, H_ - 0.6, fc=colr, ec="none"))
        ax.plot([spine_x, x0 + 2.6], [top - 2.0, top - 2.0], color="#b8b7b1", lw=1.2)
        ax.text(x0 + 3.8, top - 2.0, title, fontsize=9.2, weight="bold", color=INK, va="center")
        ax.text(x0 + 3.8, top - 4.9, line1, fontsize=7.8, color=INK2, va="center")
        if line2:
            ax.text(x0 + 3.8, top - 7.7, line2[0], fontsize=8.2, weight="bold", color=line2[1], va="center")
        last_mid = top - 2.0; y = bot - GAP
    ax.plot([spine_x, spine_x], [81.0, last_mid], color="#b8b7b1", lw=1.2)
ax.text(0.5, 13.0, "Numbers: final test 2021–26 | review test 1 Oct–20 Nov 2026.  Green = beats its naive baseline (accuracy) or buy & hold "
        "(return) in BOTH windows; red = does not; black = the headline itself.", fontsize=8.5, color=INK2)
plt.show()
""")

code(r"""
# 11d.4 Accuracy vs naive baseline, all forecasting components, all windows
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharex=True)
for ax, w in zip(axes, WINS):
    sub = ACC.xs(w, level="window"); names = [n.split(" (")[0] for n in sub.index]
    cols = [COL["Track A"] if n.startswith("Track A") else COL["Track B"] if n.startswith("Track B") else COL["5-day momentum"] for n in names]
    ax.barh(names, sub["accuracy"], color=cols, height=0.55)
    ax.scatter(sub["naive baseline"], names, marker="|", s=900, color=INK, lw=2.5, zorder=3)
    for yv, (a, b) in enumerate(zip(sub["accuracy"], sub["naive baseline"])):
        ax.text(max(a, b) + 0.015, yv, pct(a), va="center", fontsize=9, color=INK)
    ax.set_title(f"{w} ({int(sub.decisions.iloc[0]):,} decisions)", color=INK, fontsize=10.5); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1.0)); ax.set_xlim(0, 0.9); ax.grid(axis="x", color=GRID, lw=0.6)
fig.suptitle("Accuracy (bars) vs naive baseline (black tick): train-majority class for Track A, \"always up\" for Track B and momentum",
             color=INK2, fontsize=10, y=1.02)
plt.tight_layout(); plt.show()
""")

md(r"""
**Map reading.**
- **Forecasting: no reliable skill.** Track A never beats its train-majority baseline (68.1% vs 71.4% on 2016–20, 52.4% vs 61.2% on 2021–26, 50.0% vs 50.0% in the review test). Track B is below "always up" on both long windows (49.2% vs 54.9%, 50.4% vs 53.5%). It is above it only in the 35-decision review test (68.6% vs 65.7%), where one session moves accuracy by about 3 points. 5-day momentum is below "always up" in every window.
- **Strategies: nothing beats buy & hold on return.** On the 2021–26 final test buy & hold made **+208.8%**. Track A made +82.3% with a much shallower worst drawdown (−12.4% vs −31.4%) and a similar Sharpe (1.07 vs 0.98): its value is **risk control**, not return. Track B **lost** money (−20.2%, drawdown −39.5%). Donchian 20/10 had the best Sharpe (1.12) but still a lower return (+141.8%). In the review test every strategy finished at or below buy & hold's +19.6%.
- **Selection.** That is exactly why the pre-registered v2 rule, decided on 2012–2020, selected **buy & hold**. It is the headline of the review test and the content of `blockchain_ledger.json`.
""")

# ===================================================================================== PART 11e
md(r'''
---
# Part 11e — Track C: recurrent deep-learning return forecaster (GRU / LSTM) and the four agents

The course methodology asks for **an LSTM or GRU that forecasts the return at a defined horizon**, evaluated with **MAE and RMSE**, and for **four agents**: forecast, strategy, risk, execution & traceability. Tracks A and B do not fit that brief exactly: A is a multilayer perceptron classifier, and B is gradient boosting. Track C fills the gap. Its code is in `cost_project/cost_trackc.py`.

**Honest status.**
- Track C was **added on 24 Nov 2026**, after the final test of Tracks A, B and v2 had been opened (21 Nov) and after the review-test results had been seen.
- Every setting is chosen on the **2012–2015 validation years only**. They are frozen in `frozen/config_C.json` before any test row is scored, and `frozen/TRACKC_LOCK.json` is written before the test runs. Nothing is changed after the test.
- It is still **not a blind pre-registration** like v2. The researcher already knew how A, B and buy & hold had done on the test. That is why the headline stays the pre-registered v2 selection (Buy & Hold), and Track C is reported beside it.

**Design** (all fixed before the test):

| Element | Choice |
|---|---|
| Target | next-session **open-to-open return** $r_t = O_{t+2}/O_{t+1}-1$. This is exactly what a position decided at the close of *t* and filled at the open of *t+1* earns. Outcome date $= t+2$, used for purging |
| Inputs | 22 features (the 19 Track-B features + log returns over 1, 5, 10 days), as sequences of `lookback` sessions; RobustScaler and target standardisation fitted on training rows only |
| Network | Input → **GRU or LSTM** (units) → Dropout 0.2 → Dense 16 ReLU → Dense 1; Adam 1e-3, MSE loss, batch 128, ≤ 60 epochs, early stopping on a purged chronological 85/15 inner split |
| Search (validation 2012–15) | cell {GRU, LSTM} × units {16, 32} × lookback {20, 60}; criterion: **lowest validation MSE** (3 seeds). Then threshold τ ∈ {0, 0.05%, 0.10%} by validation net Sharpe (5 seeds); ties → larger τ |
| Refits | yearly walk-forward, as for Tracks A and B: confirmation 2016–20, final test 2021–26; one refit at 1 Oct 2026 for the review test; 5-seed ensemble |

**The four agents** (rules fixed in the code before the test):

| Agent | Role in Track C | Where it is in Track A |
|---|---|---|
| 1 · **Forecast** | GRU/LSTM ensemble: forecast $\hat\mu_t$ (mean of 5 seeds), uncertainty $\hat\sigma_t$ (std across seeds) and the share of seeds with $\hat\mu>0$ | MLP ensemble → $p_{SELL},p_{HOLD},p_{BUY}$ |
| 2 · **Strategy** | LONG if $\hat\mu_t>\tau$, EXIT if $\hat\mu_t<-\tau$, otherwise keep the current state (hysteresis) | BUY / SELL / HOLD agents and the judge (7.2–7.3) |
| 3 · **Risk** | long only, no leverage; size $=\min(1,\,0.40/\text{rv20})$; **new entry blocked if < 60% of seeds agree** that $\hat\mu>0$; **max-loss rule**: portfolio 20% below its peak → close and no entry for 20 sessions; cash checked at execution | 2% risk sizing, ATR stop-loss (gap-through), extreme-volatility veto, cash/position checks |
| 4 · **Execution & traceability** | fill at the next open, 0.05% slippage + 0.10% commission, 0.10 rebalance band (the same engine as Track B / v2); one event record per session with the fields of the course's §9 | simulator (7.5) and `blockchain_ledger.json` (13.4) |
''')

code(r'''
# 11e.1 Frozen configuration, lock, and the validation search (2012–2015 only)
import cost_trackc as TC
CFG_C = json.load(open(os.path.join(FROZEN, "config_C.json"))); LOCK_C = json.load(open(os.path.join(FROZEN, "TRACKC_LOCK.json")))
S_C = json.load(open(os.path.join(RES, "C_summary.json")))
check("Track C configuration frozen before its test started", CFG_C["frozen_at"] < LOCK_C["started"],
      f"frozen {CFG_C['frozen_at']} → test started {LOCK_C['started']}")
check("Track C test used the frozen configuration", all(LOCK_C["config_C"][k] == CFG_C[k] for k in ("cell", "units", "lookback", "tau")))
check("Track C run on the same frozen data", LOCK_C["data_sha"] == REPORT["COST"]["sha256"])
srch = pd.read_csv(os.path.join(RES, "C_validation_search.csv"))
display(Markdown(f"**Selected:** {CFG_C['cell']} · {CFG_C['units']} units · lookback {CFG_C['lookback']} · τ = {100 * CFG_C['tau']:.2f}% "
                 f"— validation RMSE {CFG_C['val_RMSE_pct']:.4f}% vs {CFG_C['val_RMSE_zero_pct']:.4f}% for the zero forecast"))
display(srch[["cell", "units", "lookback", "val_MSE_x1e4", "MAE_%", "RMSE_%", "RMSE_zero_%", "directional_acc_%", "IC_spearman"]].round(4))
display(pd.read_csv(os.path.join(RES, "C_validation_tau.csv")).assign(**{"tau %": lambda x: 100 * x.tau})[["tau %", "return_%", "max_dd_%", "sharpe_ann252", "trades"]].round(3))
''')

code(r'''
# 11e.2 Forecast quality: MAE / RMSE against naive forecasts, directional accuracy, rank correlation (all out of sample)
P_C = {w: pd.read_csv(os.path.join(RES, f"C_{w}_predictions.csv"), index_col=0, parse_dates=True) for w in ("confirm", "holdout", "octnov")}
FC = pd.DataFrame({lab: TC.forecast_metrics(P_C[w]) for w, lab in (("confirm", "confirmation 2016–20"), ("holdout", "final test 2021–26"),
                                                                  ("octnov", "review Oct–Nov 2026"))}).T
check("Track C forecast metrics equal the official run", all(np.isclose(FC.iloc[i]["RMSE_%"], S_C[w]["forecast"]["RMSE_%"])
      for i, w in enumerate(("confirm", "holdout", "octnov"))))
check("Track C purging: every training outcome before its refit boundary",
      all(pd.Timestamp(r["last_train_outcome"]) < pd.Timestamp(r["boundary"]) for w in ("confirm", "holdout", "octnov") for r in S_C[w]["refits"]))
show = FC[["n", "MAE_%", "MAE_zero_%", "MAE_trainmean_%", "RMSE_%", "RMSE_zero_%", "RMSE_trainmean_%",
           "directional_acc_%", "always_up_acc_%", "IC_spearman", "mean_seed_sd_%"]]
display(show.rename(columns={"MAE_zero_%": "MAE zero fcst %", "MAE_trainmean_%": "MAE train-mean %", "RMSE_zero_%": "RMSE zero fcst %",
                             "RMSE_trainmean_%": "RMSE train-mean %", "always_up_acc_%": "always-up acc %",
                             "mean_seed_sd_%": "seed std %"}).round(4))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
p = P_C["holdout"].dropna(subset=["fwd"])
axes[0].scatter(100 * p.mu, 100 * p.fwd, s=6, alpha=0.35, color=COL["Track B"], edgecolor="none")
axes[0].axhline(0, color=INK2, lw=0.8); axes[0].axvline(0, color=INK2, lw=0.8)
axes[0].set_title("Final test: forecast vs realised next open-to-open return", fontsize=11, loc="left")
axes[0].set_xlabel("forecast %"); axes[0].set_ylabel("realised %")
xs = np.arange(len(FC))
for j, (c_, lab, colr) in enumerate([("RMSE_%", "Track C RMSE", "#7a52c7"), ("RMSE_zero_%", "zero forecast RMSE", "#9b9a96")]):
    axes[1].bar(xs + (j - 0.5) * 0.38, FC[c_], 0.36, label=lab, color=colr)
axes[1].set_xticks(xs, FC.index, fontsize=9); axes[1].set_ylabel("%"); axes[1].legend(frameon=False, fontsize=9)
axes[1].set_title("RMSE: Track C vs always forecasting 0", fontsize=11, loc="left")
plt.tight_layout(); plt.show()
''')

code(r'''
# 11e.3 The four agents on every window: portfolio from USD 1M, re-run here from the saved forecasts and checked
COL["Track C"] = "#7a52c7"
E_C, T_C, EV_C = {}, {}, {}
for w in ("confirm", "holdout", "octnov"):
    eq, wts, ev, s = TC.run_agents(P_C[w], d, CFG_C["tau"], agent_id=f"COST-C-{CFG_C['cell']}")
    off = pd.read_csv(os.path.join(RES, f"C_{w}_equity.csv"), index_col=0, parse_dates=True)["Track C"]
    eq_nb, _ = simulate_w(wts, d)                                     # this notebook's own engine, same weights
    check(f"Track C {w}: agents reproduce the official portfolio and this notebook's engine",
          np.allclose(eq.values, off.values, rtol=1e-12) and np.allclose(eq.values, eq_nb.reindex(eq.index).values, rtol=1e-10),
          f"final ${eq.iloc[-1]:,.0f}")
    E_C[w], EV_C[w] = eq, ev
    T_C[w] = {**perf(eq), "trades": s["trades"], "fees_usd": s["fees_usd"], "slippage_usd": s["slippage_usd"],
              "exposure_%": float(100 * (wts > 0).mean()), "max-loss rule triggers": int(ev.risk_reason.str.startswith("max-loss rule").sum()),
              "entries blocked (seed disagreement)": int(ev.risk_reason.str.startswith("entry blocked").sum())}
display(pd.DataFrame(T_C).T.round(3))
E_hold["Track C"], E_rev["Track C"] = E_C["holdout"], E_C["octnov"]
plot_lines([(k, E_hold[k], COL[k]) for k in ("Buy & Hold", "Track A", "Track B", "Track C")],
           "FINAL TEST 2021 → 2026-11-20: Track C vs the other tracks (USD millions, hypothetical)", "USD millions", scale=1e6, fmt="${:.2f}M")
display(Markdown("**Event log of the execution agent (review test, last 5 sessions)** — the fields required by the course's §9 "
                 "(date, agent id, forecast, signal, action, quantity, value before/after):"))
display(EV_C["octnov"].tail(5).round(4))
''')

code(r'''
# 11e.4 Live reproduction of the review-test refit (5 GRU/LSTM trainings, a few minutes)
t0 = time.time(); p_live, info_live = TC.review_window(d, CFG_C)
dmax = float(np.abs(p_live.mu.values - P_C["octnov"].mu.values).max())
check("Track C review refit reproduced live", dmax < 1e-6 and info_live["train_rows"] == S_C["octnov"]["refits"][0]["train_rows"],
      f"max forecast difference {dmax:.1e} (return units), {info_live['train_rows']} training rows, {time.time() - t0:.0f}s")
''')

md(r'''
### Reading (Track C)
- **Forecasting: no skill, the same as Tracks A and B.**
  - On the final test, the LSTM's RMSE is 1.3948%, against 1.3956% for always forecasting 0: a 0.06% difference. Its MAE is slightly *worse* than the zero forecast (1.0480% vs 1.0471%).
  - On 2016–20 it is worse than the zero forecast on both measures.
  - Directional accuracy is 49.6%, against 53.5% for "always up", and the rank correlation with the realised return is 0.006.
  - The 2012–15 validation edge (RMSE 1.0180% vs 1.0215%) did not survive out of sample.
- **Portfolio (USD 1M, costs included).**
  - Final test: **+90.2%**, Sharpe 0.69, max drawdown −20.6%, 57 transactions, 70.8% exposure. Buy & hold made +208.8% (Sharpe 0.98, −31.4%), and Track A +82.3%.
  - Confirmation 2016–20: +74.5%, against +166.5% for buy & hold.
  - Like Track A, the agents reduce the drawdown but give up most of the return. The 20% max-loss rule fired once.
- **Review test:** the strategy agent stayed long for the whole window, so the result equals buy & hold's (+19.6%).
- **Conclusion:** the recurrent network asked for by the course brief now forecasts returns and drives four explicit agents. It confirms the project's finding: COST's next-day return is not predictable from these features, and nothing beats buy & hold on net profit.
''')

# ===================================================================================== PART 11f
md(r'''
---
# Part 11f — Net profit statement for every strategy (course §8)

The course defines the objective as **Profit net = V_T − V_0 − Costs**. In this notebook every portfolio value is already **after** costs, so the identity is shown explicitly:
- **gross profit (before costs)** = V_T + costs − V_0;
- **costs** = commissions (0.10%) + slippage (0.05%) on every fill;
- **net profit** = gross profit − costs = V_T − V_0.

The table also shows the number of transactions and the **win rate of the closed round trips** (entry to full exit). A position still open at the end is reported separately, valued at the last close.
''')

code(r'''
# 11f.1 Net profit, costs, trades and win rate (USD 1M cash at each start)
def simulate_w_units(w, px):
    """simulate_w with the units held after every fill (to count round trips); checked against simulate_w."""
    cash, units = INITIAL, 0.0; eq, U = {w.index[0]: INITIAL}, {w.index[0]: 0.0}
    for t, tgt in w.items():
        pos = px.index.get_loc(t)
        if pos + 1 >= len(px): break
        o, cl, nxt = float(px.Open.iloc[pos + 1]), float(px.Close.iloc[pos + 1]), px.index[pos + 1]
        E = cash + units * o; cur = units * o / E if E > 0 else 0.0
        if ((tgt > 0) != (units > 0)) or abs(tgt - cur) > CONFIG["rebalance_band"]:
            du = (tgt * E / o if tgt > 0 else 0.0) - units
            if du > 0:
                price = o * (1 + SLIP); du = min(du, cash / (price * (1 + FEE))); cash -= du * price * (1 + FEE); units += du
            else:
                price = o * (1 - SLIP); cash += -du * price * (1 - FEE); units += du
                if tgt == 0: units = 0.0
        eq[nxt] = cash + units * cl; U[nxt] = units
    return pd.Series(eq), pd.Series(U)

def weights(pB):
    idx = pB.index; volw = (CONFIG["vol_target"] / d.rv20).clip(upper=1.0); cc = d.Close
    hi, lo = d.High.rolling(20).max().shift(1), d.Low.rolling(10).min().shift(1); don, posn = [], 0.0
    for t in d.index: posn = 1.0 if cc[t] > hi[t] else (0.0 if cc[t] < lo[t] else posn); don.append(posn)
    return {"Track B": ((pB.p_up > CONFIG["p_threshold"]).astype(float) * volw.reindex(idx)).fillna(0.0),
            "Donchian 20/10": pd.Series(don, index=d.index).reindex(idx),
            "SMA50 vol-target": ((cc > cc.rolling(50).mean()).astype(float) * volw).reindex(idx),
            "5-day momentum": sig5.reindex(idx)}

def statement(eq, costs, trips, extra_trades=None):
    V0, VT = float(eq.iloc[0]), float(eq.iloc[-1]); pf = perf(eq)
    closed = trips[~trips.open] if len(trips) else trips
    return {"V_0 USD": V0, "V_T USD": VT, "costs USD": costs, "gross profit USD": VT - V0 + costs, "net profit USD": VT - V0,
            "return %": pf["return_%"], "CAGR %": pf["cagr_%"], "max DD %": pf["max_dd_%"], "Sharpe": pf["sharpe_ann252"],
            "transactions": extra_trades if extra_trades is not None else np.nan,
            "closed round trips": len(closed), "win rate (closed) %": 100 * (closed.pnl > 0).mean() if len(closed) else np.nan,
            "open at end": bool(len(trips) and trips.open.iloc[-1])}

def all_statements(pA, pB, pC, eq_head, label_head):
    rows = {}
    # headline / buy & hold: one buy at the first open, never sold
    o1 = float(d.Open.loc[eq_head.index[1]]); u = INITIAL / (o1 * (1 + SLIP) * (1 + FEE))
    rows[label_head] = statement(eq_head, u * o1 * (1 + SLIP) * FEE + u * o1 * SLIP,
                                 pd.DataFrame([{"pnl": float(eq_head.iloc[-1]) - INITIAL, "open": True}]), 1)
    eqA, logA, sA = simulate(pA, d, "FULL")
    rowA = statement(eqA, sA["fees_usd"] + sA["slippage_usd"], pd.DataFrame(columns=["pnl", "open"]), sA["executions"])
    rowA.update({"closed round trips": sA["closed_trades"], "win rate (closed) %": sA["win_rate_%"], "open at end": sA["open_units"] > 0})
    rows["Track A · agents + judge"] = rowA
    for k, w in weights(pB).items():
        eq, s = simulate_w(w, d); eq2, U = simulate_w_units(w, d)
        assert np.allclose(eq.values, eq2.values, rtol=1e-12), k
        rows[k if k != "Track B" else "Track B · vol-targeted"] = statement(eq, s["fees_usd"] + s["slippage_usd"],
                                                                             TC.round_trips(U, d.Open, eq.index, d), s["trades"])
    eqC, wC, evC, sC = TC.run_agents(pC, d, CFG_C["tau"])
    rows["Track C · GRU/LSTM + 4 agents"] = statement(eqC, sC["fees_usd"] + sC["slippage_usd"],
                                                      TC.round_trips(evC.set_index("fill_date").units_after, d.Open, eqC.index, d), sC["trades"])
    return pd.DataFrame(rows).T

NP_hold = all_statements(pA_hold, pB_hold, P_C["holdout"], E_hold["Buy & Hold"], "Buy & Hold")
NP_rev = all_statements(pA_rev, pB_rev, P_C["octnov"], E_rev["v2 Buy & Hold (headline)"], "v2 Buy & Hold (headline)")
for nm, T_ in (("final test", NP_hold), ("review test", NP_rev)):
    check(f"net-profit identity holds ({nm}): gross − costs = V_T − V_0",
          np.allclose((T_["gross profit USD"] - T_["costs USD"]).astype(float), (T_["V_T USD"] - T_["V_0 USD"]).astype(float)))
check("net-profit table: Track A and Track B equal the official results",
      abs(NP_hold.loc["Track A · agents + judge", "V_T USD"] - E_hold["Track A"].iloc[-1]) < 1e-6
      and abs(NP_hold.loc["Track B · vol-targeted", "V_T USD"] - E_hold["Track B"].iloc[-1]) < 1e-6)
fmt = {c: "{:,.0f}" for c in ("V_0 USD", "V_T USD", "costs USD", "gross profit USD", "net profit USD")}
fmt.update({c: "{:.1f}" for c in ("return %", "CAGR %", "max DD %", "win rate (closed) %")}); fmt["Sharpe"] = "{:.2f}"
display(Markdown("**Final test 2021-01-04 → 2026-11-20**")); display(NP_hold.style.format(fmt, na_rep="—"))
display(Markdown("**Review test 1 Oct → 20 Nov 2026** (CAGR not meaningful over 7 weeks)"))
display(NP_rev.drop(columns=["CAGR %"]).style.format({k: v for k, v in fmt.items() if k != "CAGR %"}, na_rep="—"))
''')
# ===================================================================================== PART 11g
md(r'''
---
# Part 11g — 17 technical strategies (from `Strategies.jpeg`) under the same protocol

`Strategies.jpeg` lists 28 results of another study, covering 17 strategy types (RSI threshold, Bollinger / Keltner / %B mean reversion, BB+RSI, linear-regression slope, ATR breakout, SMA / EMA / VWMA crossovers, bandwidth squeeze, pivot bounce, volume-trend, MACD zero cross, Ichimoku, CCI). Its numbers were measured on **other tickers** (TSLA, HYG, XLB, SPY, …) and were picked as the best out of many tests. They say nothing about COST.

**Protocol** (`cost_project/cost_rules.py`; settings in `frozen/config_rules.json`, lock in `frozen/RULES_LOCK.json`):
- **Execution:** long only, no leverage; signal at the close of *t*, fill at the next open; 0.10% commission + 0.05% slippage; USD 1M cash at the start of every window. The engine is the same as for Track B / v2.
- **Parameters:** a small standard grid for each strategy. The choice is the **highest net Sharpe on 2000–2015 only**.
- **Qualification**, fixed before the test, the same rule as v2. On **2016–2020** a strategy must have net profit > 0, Sharpe ≥ buy & hold, **and** a shallower max drawdown than buy & hold.
- **Final test:** run once for **all** 17 strategies, so nothing is cherry-picked. A strategy that looks good only on the test is **not adopted**: that would be selection on the holdout.
- **Disclosure:** like Track C, this was added after the final test of A, B and v2 had been opened.
''')

code(r'''
# 11g.1 Selection (2000–2015) and qualification (2016–2020), checked and recomputed
import cost_rules as RL
CFG_R = json.load(open(os.path.join(FROZEN, "config_rules.json"))); LOCK_R = json.load(open(os.path.join(FROZEN, "RULES_LOCK.json")))
check("rule strategies: settings frozen before their test", CFG_R["frozen_at"] < LOCK_R["started"],
      f"{CFG_R['frozen_at']} → {LOCK_R['started']}")
check("rule strategies: every indicator is causal (truncation test)", all(v["causal"] for v in CFG_R["strategies"].values()),
      f"{len(CFG_R['strategies'])} strategies")
df_raw = RL.cp.load()[0]
sel = pd.DataFrame({k: {"parameters (chosen on 2000–15)": ", ".join(f"{a}={b}" for a, b in v["params"].items()),
                        "2000–15 Sharpe": v["selection"]["sharpe_ann252"], "2016–20 return %": v["confirm"]["return_%"],
                        "2016–20 Sharpe": v["confirm"]["sharpe_ann252"], "2016–20 max DD %": v["confirm"]["max_dd_%"],
                        "2016–20 trades": v["confirm"]["trades"], "qualified": v["qualified"]} for k, v in CFG_R["strategies"].items()}).T
bhc = CFG_R["buy_hold"]["confirm"]
k0 = "price_sma_crossover"; e_, s_ = RL.run(df_raw, RL.sig(k0, df_raw, CFG_R["strategies"][k0]["params"]), "confirm")
check("rule strategies: 2016–20 result recomputed", abs(e_.iloc[-1] - CFG_R["strategies"][k0]["confirm"]["final_usd"]) < 1e-6)
display(Markdown(f"**Buy & hold 2016–20:** return {bhc['return_%']:.1f}%, Sharpe {bhc['sharpe_ann252']:.2f}, max DD {bhc['max_dd_%']:.1f}% "
                 f"→ **qualified: {', '.join(k for k, v in CFG_R['strategies'].items() if v['qualified']) or 'none'}**"))
display(sel.style.format({"2000–15 Sharpe": "{:.2f}", "2016–20 return %": "{:.1f}", "2016–20 Sharpe": "{:.2f}", "2016–20 max DD %": "{:.1f}"}))
''')

code(r'''
# 11g.2 Final test 2021 → 2026-11-20 and review test, ALL strategies (recomputed live and checked against the locked run)
TR = pd.read_csv(os.path.join(RES, "rules_test_results.csv"), index_col=[0, 1])
live = {}
for k, v in CFG_R["strategies"].items():
    e_, s_ = RL.run(df_raw, RL.sig(k, df_raw, v["params"]), "holdout"); live[k] = e_
check("rule strategies: final-test results reproduced live", all(abs(live[k].iloc[-1] - TR.loc[("holdout", k), "final_usd"]) < 1e-6 for k in live),
      f"{len(live)} strategies")
check("rule strategies: buy & hold leg equals the project's buy & hold", abs(TR.loc[("holdout", "Buy & Hold"), "final_usd"] - E_hold["Buy & Hold"].iloc[-1]) < 1.0,
      f"${TR.loc[('holdout', 'Buy & Hold'), 'final_usd']:,.0f} vs ${E_hold['Buy & Hold'].iloc[-1]:,.0f}")
H_ = TR.loc["holdout"].astype({"return_%": float, "sharpe_ann252": float, "max_dd_%": float, "net_profit_usd": float, "costs_usd": float})
V_ = TR.loc["octnov"].astype({"return_%": float})
tab = pd.DataFrame({"final-test net profit USD": H_.net_profit_usd, "costs USD": H_.costs_usd, "return %": H_["return_%"],
                    "Sharpe": H_.sharpe_ann252, "max DD %": H_["max_dd_%"], "trades": H_.trades, "review return %": V_["return_%"],
                    "qualified before test": H_.qualified}).sort_values("return %", ascending=False)
display(tab.style.format({"final-test net profit USD": "{:,.0f}", "costs USD": "{:,.0f}", "return %": "{:.1f}", "Sharpe": "{:.2f}",
                          "max DD %": "{:.1f}", "review return %": "{:.1f}"}, na_rep="—"))
fig, ax = new_ax("Final test: return vs max drawdown of the 17 rule strategies (USD 1M, costs included)", "return %", (11, 5))
rs = H_.drop("Buy & Hold")
ax.scatter(rs["max_dd_%"], rs["return_%"], s=36, color=COL["Donchian 20/10"], edgecolor=SURFACE, lw=1, zorder=3)
for k, r in rs.iterrows(): ax.annotate(k, (r["max_dd_%"], r["return_%"]), fontsize=7.5, color=INK2, xytext=(4, 2), textcoords="offset points")
b_ = H_.loc["Buy & Hold"]; ax.scatter([b_["max_dd_%"]], [b_["return_%"]], s=90, marker="D", color=COL["Buy & Hold"], zorder=4)
ax.annotate("Buy & Hold", (b_["max_dd_%"], b_["return_%"]), fontsize=9, color=INK, xytext=(5, -12), textcoords="offset points")
ax.axhline(0, color=INK2, lw=0.8); ax.set_xlabel("max drawdown % (closer to 0 is better)")
plt.tight_layout(); plt.show()
n_prof = int((rs.net_profit_usd > 0).sum()); n_beat = int((rs["return_%"] > b_["return_%"]).sum())
display(Markdown(f"**{n_prof} of {len(rs)} strategies made a net profit on the final test; {n_beat} beat buy & hold's "
                 f"{b_['return_%']:.1f}%.**"))
''')

md(r'''
### Reading (rule strategies)
- **None of the 17 strategies qualified.** On 2016–20, buy & hold made +166.5% with a Sharpe of 1.03. Most rules made money, up to +88.6% for %B reversion, but none matched buy & hold's Sharpe while also having a shallower drawdown.
- **Final test:** 12 of 17 made a net profit, but **none beat buy & hold's +208.8%**. The best were MACD zero cross (+117.7%), EMA 20/50 (+108.4%) and ATR breakout (+91.8%). Mean-reversion rules (RSI, Bollinger, Keltner, CCI) lost money or broke even: buying dips in a stock that trends up for years means sitting in cash most of the time.
- **MACD zero cross had a higher Sharpe than buy & hold on the test** (1.10 vs 0.98) and half the drawdown (−15.5% vs −31.4%). It had **failed** qualification on 2016–20 (Sharpe 0.27), so adopting it now would be choosing on the holdout. It is recorded as an observation, not adopted. With 17 strategies tried, one beating buy & hold's Sharpe by chance is expected.
- **The picture's Sharpe ratios (1.5–2.9) do not transfer.** They are the best of many tests on other tickers. On COST, the best pre-chosen rule reached a test Sharpe of 0.82 (EMA crossover); MACD's 1.10 is set aside above.
- **Decision:** no rule strategy is integrated as a trading strategy. All 17 are kept in the notebook as additional technical-rule baselines, which the course brief asks for.
''')

# ===================================================================================== PART 11h
md(r'''
---
# Part 11h — Review window: EVERY strategy, USD 1M cash on 1 Oct 2026, up to the latest session

This is the **test window of the project**: 1 October → 30 November 2026, starting from USD 1,000,000 cash. Every strategy in the notebook is run on it:
- the headline;
- Tracks A, B and C;
- the momentum and technical baselines;
- **the 17 rule strategies of `Strategies.jpeg`**.

How it works:
- **Settings:** each strategy uses its frozen settings: rule parameters from 2000–2015, models refit once on outcomes before 1 Oct. Nothing is chosen on this window.
- **Warm-up:** indicators use the sessions before 1 Oct only as history. Decisions start at the close of 1 Oct and fill at the next open, with the same costs.
- **Extension:** `cost_project/cost_forward.py` extends the window with each new completed session. On every date that is already in the locked review run, each curve must be **identical** to it, or the script stops.
- **Pending decisions:** the last decision fills at the next open. The window closes on 30 Nov.
''')

code(r'''
# 11h.1 Leaderboard on the review window (latest forward update)
import glob
FWR = sorted(glob.glob(os.path.join(RES, "forward_*_summary.json")))[-1]; FSR = json.load(open(FWR))
EQR = pd.read_csv(FWR.replace("_summary.json", "_review_equity.csv"), index_col=0, parse_dates=True)
POSR = pd.read_csv(FWR.replace("_summary.json", "_review_positions.csv"), index_col=0, parse_dates=True)
ckr = FSR["review_window_checks"]
check("review window: every strategy identical to the locked review run on common dates",
      ckr["rules_equal_locked_on_common_dates"] and ckr["trackC_equal_locked_on_common_dates"] and ckr["headline_equal_locked_on_common_dates"],
      f"Track C forecast diff {ckr['trackC_max_forecast_diff_vs_locked']:.1e}")
check("review window: headline equals the ledger's v2 portfolio on common dates",
      np.allclose(EQR["v2 Buy & Hold (headline)"].reindex(eq_v2.index).values, eq_v2.values, rtol=1e-9))
check("review window: Track B, Donchian and SMA50 equal Part 11b on common dates",
      all(np.allclose(EQR[a].reindex(E_rev[b].index).values, E_rev[b].values, rtol=1e-9)
          for a, b in (("Track B · vol-targeted", "Track B"), ("Donchian 20/10", "Donchian 20/10"), ("SMA50 vol-target", "SMA50 vol-target"))))
check("review window: latest bar is final (not provisional)", not FSR["data_report"].get("provisional", False),
      f"data to {FSR['data_end']}, fetched {FSR['data_report']['fetched_at']}")
LB = pd.DataFrame(FSR["review_window_all_strategies"]).T
LB = pd.DataFrame({"final USD": LB.final_usd.astype(float), "net profit USD": LB.final_usd.astype(float) - INITIAL,
                   "return %": LB["return_%"].astype(float), "max DD %": LB["max_dd_%"].astype(float),
                   "transactions": LB.trades.astype(int), "costs USD": LB.costs_usd.astype(float),
                   "position for next open": LB.next_open_weight.astype(float).map(lambda w: "cash" if w == 0 else f"long {100 * w:.0f}%")})
LB["vs headline (pp)"] = LB["return %"] - LB.loc["v2 Buy & Hold (headline)", "return %"]
LB = LB.sort_values(["return %", "max DD %"], ascending=[False, False])
display(Markdown(f"### 1 Oct → close of **{FSR['data_end']}** ({len(EQR) - 1} sessions) — USD 1M cash at the start, costs included"))
display(LB.style.format({"final USD": "{:,.0f}", "net profit USD": "{:+,.0f}", "return %": "{:+.2f}", "max DD %": "{:.2f}",
                         "costs USD": "{:,.0f}", "vs headline (pp)": "{:+.2f}"}))
''')

code(r'''
# 11h.2 Portfolio paths on the review window (main strategy Track C, buy & hold, the other model tracks, the best and worst rule)
rules_only = [c for c in EQR.columns if c.startswith("rule · ")]
best_r = max(rules_only, key=lambda c: EQR[c].iloc[-1]); worst_r = min(rules_only, key=lambda c: EQR[c].iloc[-1])
colr = {"Track C · LSTM + 4 agents": COL["Track C"], "v2 Buy & Hold (headline)": COL["Buy & Hold"], "Track A · agents + judge": COL["Track A"],
        "Track B · vol-targeted": COL["Track B"], best_r: COL["Donchian 20/10"], worst_r: COL["SMA50 vol-target"]}
label = {"Track C · LSTM + 4 agents": "Track C · LSTM + 4 agents (MAIN, = buy & hold path)",
         "v2 Buy & Hold (headline)": "Buy & Hold (pre-registered benchmark)"}
series = [(label.get(k, k), EQR[k], c) for k, c in colr.items()]
plot_lines(series, f"Review window 1 Oct → {FSR['data_end']}: portfolio value (USD millions, hypothetical, costs included)",
           "USD millions", scale=1e6, fmt="${:.3f}M", pad_days=12, datefmt="%d %b")
fig, ax = new_ax("Return on the review window, every strategy (%)", "%", (11, 6.4))
lb = LB["return %"].sort_values()
cols = [COL["Buy & Hold"] if k.startswith("v2") else COL["Track A"] if k.startswith("Track A") else COL["Track B"] if k.startswith("Track B")
        else COL["Track C"] if k.startswith("Track C") else COL["Donchian 20/10"] if k.startswith("rule") else "#9b9a96" for k in lb.index]
ax.barh(lb.index, lb.values, color=cols, height=0.7)
for y, v in enumerate(lb.values): ax.text(v + (0.25 if v >= 0 else -0.25), y, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK2)
ax.axvline(0, color=INK2, lw=0.8); ax.tick_params(axis="y", labelsize=8.5)
plt.tight_layout(); plt.show()
''')

code(r'''
# 11h.3 Rule strategies: what each one did in the window (entries/exits at the next open)
tr = []
for c in rules_only:
    w = POSR[c]; ch = w.diff().fillna(w.iloc[0]); ev = [(t, "BUY" if v > 0 else "SELL") for t, v in ch.items() if v != 0]
    nxt = lambda t: EQR.index[EQR.index.get_loc(t) + 1].date() if EQR.index.get_loc(t) + 1 < len(EQR) else "next open"
    tr.append({"strategy": c.replace("rule · ", ""), "parameters": ", ".join(f"{a}={b}" for a, b in CFG_R["strategies"][c.replace("rule · ", "")]["params"].items()),
               "decisions (signal date → fill)": "; ".join(f"{a} {t.date()}→{nxt(t)}" for t, a in ev) or "no signal — stayed in cash",
               "return %": LB.loc[c, "return %"]})
display(pd.DataFrame(tr).set_index("strategy").sort_values("return %", ascending=False).style.format({"return %": "{:+.2f}"}))
''')

md(r'''
### Reading (review window, all strategies)
Executed with data to the **final close of 23 Nov 2026**. Today's (24 Nov) session had not closed when the data were fetched, so it is not included. All values are USD 1M cash on 1 Oct, with costs.
- **Nothing beat the headline.** The pre-registered v2 Buy & Hold is at **$1,191,825 (+19.18%)**.
  - **Track C (LSTM + 4 agents)** and the **ATR-breakout** rule are exactly level with it. Both were long from the 2 Oct open and never traded again.
- **Trend rules gained, but entered late.**
  - Donchian 20/10, SMA50 vol-target and BB-bandwidth bought on 7 Oct (+16.69%).
  - MACD (+13.68%), VWMA (+11.35%), regression slope (+10.79%), EMA 20/50, SMA200 and volume-trend (+10.00%), and Ichimoku (+9.64%) bought between 13 and 26 Oct.
  - Each missed the part of the rise that came before its signal.
- **Track B: +14.30%** with 9 transactions ($14,414 of costs). **5-day momentum: +13.43%** with 6 transactions; it went to cash after the close of 20 Nov.
- **Mean-reversion rules never traded.** RSI threshold, RSI mean reversion, Bollinger, Keltner, BB+RSI and CCI wait for an oversold dip, and COST rose steadily from 1 Oct without one.
  - %B reversion was in for 3 days (+1.83%).
  - **Pivot bounce lost 2.65%** in 5 transactions.
  - **Track A** stayed in cash (0.0%), as in Part 11b.
- **Positions for the next open (24 Nov):** the headline, Track B, Track C and most trend rules are long. Momentum, Track A and the mean-reversion rules are in cash.
- The window closes on **30 Nov**. Re-run `cost_project/cost_forward.py` after each US close to add the remaining sessions; every earlier date is checked against the locked run.
''')

# ===================================================================================== PART 12
md(r'''
---
# Part 12 — Error analysis
*Where* do the models fail? Both windows are analysed. Nothing here feeds back into any model.
''')

code(r'''
# 12.1 Accuracy by calendar year (balanced accuracy vs chance)
def yearly_cls(pA, pB):
    out = {}
    for Y in sorted(set(pA.index.year)):
        a = pA[(pA.index.year == Y) & (pA.label >= 0)]; b = pB[(pB.index.year == Y) & pB.y.notna()]
        out[Y] = {"A balanced acc": balanced_accuracy_score(a.label.astype(int), a[["p_sell", "p_hold", "p_buy"]].values.argmax(1)),
                  "B balanced acc": balanced_accuracy_score(b.y.astype(int), (b.p_up > 0.5).astype(int)),
                  "B always-up acc": b.y.mean(), "B accuracy": ((b.p_up > 0.5).astype(int) == b.y).mean()}
    return pd.DataFrame(out).T
ya = pd.concat([yearly_cls(pA_conf, pB_conf), yearly_cls(pA_hold, pB_hold)])
display(pct_cols(ya, list(ya.columns)))
fig, ax = new_ax("Balanced accuracy by year (Track A chance = 33.3%, Track B chance = 50%)", None, (12, 3.8))
ax.plot(ya.index, ya["A balanced acc"], "o-", color=COL["Track A"], lw=2, label="Track A"); ax.plot(ya.index, ya["B balanced acc"], "o-", color=COL["Track B"], lw=2, label="Track B")
ax.axhline(1 / 3, color=COL["Track A"], lw=0.8, ls=":"); ax.axhline(0.5, color=COL["Track B"], lw=0.8, ls=":"); ax.axvline(2020.5, color=INK2, lw=0.8)
ax.text(2020.55, ax.get_ylim()[1] * 0.98, "final test →", va="top", fontsize=9, color=INK2); ax.legend(loc="lower left")
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
end_label(ax, ya.index[-1], ya["A balanced acc"].iloc[-1], "Track A"); end_label(ax, ya.index[-1], ya["B balanced acc"].iloc[-1], "Track B")
plt.tight_layout(); plt.show()
''')

code(r'''
# 12.2 Performance by volatility regime (ATR% terciles fixed on pre-2016 data → no look-ahead in the bucketing)
q1, q2 = d.atr_pct[d.index < "2016-01-01"].quantile([1 / 3, 2 / 3])
def regime(x): return np.where(x <= q1, "low vol", np.where(x <= q2, "mid vol", "high vol"))
rows = []
for name, pA, pB in (("confirmation", pA_conf, pB_conf), ("final test", pA_hold, pB_hold)):
    a = pA[pA.label >= 0]; b = pB[pB.y.notna()]
    ra, rb = regime(d.atr_pct.reindex(a.index).values), regime(d.atr_pct.reindex(b.index).values)
    for g in ("low vol", "mid vol", "high vol"):
        am, bm = ra == g, rb == g
        rows.append({"window": name, "regime": g, "sessions": int(am.sum()),
                     "A balanced acc": balanced_accuracy_score(a.label[am].astype(int), a[["p_sell", "p_hold", "p_buy"]].values[am].argmax(1)),
                     "B accuracy": ((b.p_up[bm] > 0.5).astype(int) == b.y[bm]).mean(), "B always-up": b.y[bm].mean(),
                     "next-day COST return, mean %": 100 * d.fwd_ret.reindex(a.index)[am].mean()})
display(pct_cols(pd.DataFrame(rows), ["A balanced acc", "B accuracy", "B always-up"]).round(3))
''')

md(r'''
**Error-analysis findings.**
- Neither track is consistently above chance in any year or in any volatility regime. **The absence of skill is structural**: it is not limited to one bad year.
- Track B's accuracy tracks the share of up days. When the market drifts up strongly, its "down" calls are simply wrong more often.
''')

# ===================================================================================== PART 13
md(r'''
---
# Part 13 — Production layer
## 13.1 System architecture
```
 ┌────────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────────────┐   ┌──────────────┐   ┌────────────────────┐
 │ Data feed  │ → │ Validation   │ → │ Features     │ → │ Model (yearly     │ → │ Agents BUY / │ → │ Execution at next  │
 │ COST, SPX  │   │ hash + QC    │   │ 47 + 19      │   │ refit, frozen cfg)│   │ SELL / HOLD  │   │ open (paper)       │
 └────────────┘   └──────────────┘   └──────────────┘   └───────────────────┘   │ + Judge      │   └─────────┬──────────┘
                                                                                └──────────────┘             │
                        project_ledger.json (every change)  ◄───────────────┬──────────────────────────────┘
                        blockchain_ledger.json (test decisions) ◄───────────┘
```

## 13.2 Daily operating procedure (paper trading)
| Step | When (New York time) | Action | Fail-safe |
|---|---|---|---|
| 1 | after the 16:00 close | Download the COST and SPX bar; append it to the data with a new hash | If the bar is missing, incomplete or inconsistent, **no decision** is made that day |
| 2 | — | Recompute the features; the causality and quality checks must pass | Any failed check stops the run |
| 3 | — | Apply **the current year's frozen model** (no retraining mid-year) | The model version is recorded in every decision block |
| 4 | — | Agents and judge produce BUY / SELL / HOLD | Low conviction (top probability below 0.40) forces HOLD |
| 5 | next 09:30 open | Fill at the open, with costs | Stop-loss checked against the session's low |
| 6 | — | Append the decision to `blockchain_ledger.json` and verify the chain | A ledger that fails verification stops trading |
| 7 | each 1 January | Yearly refit using only purged labels; log it in `project_ledger.json` | Architecture and hyperparameters stay frozen |

**Monitoring and kill-switch (proposed).**
- Pause the system if:
  - the 60-day rolling drawdown exceeds the worst drawdown of the final test (−12.4%);
  - rolling balanced accuracy stays below chance for 6 months;
  - exposure departs from its historical 25–60% band.
- These limits come from the final test, so they would be fixed *before* forward trading starts.
''')

code(r'''
# 13.3 Today's decision, explained step by step (decision at the close of the last session)
last_dt = pA_hold.index[-1]; prow = pA_hold.iloc[-1]; r_last = d.loc[last_dt]
c_ = make_ctx(r_last, prow); b_, s_, h_ = buy_agent(c_), sell_agent(c_), hold_agent(c_)
units_now = logA_hold.units.iloc[-1]; cash_now = logA_hold.cash.iloc[-1]
dec_, why_ = judge(c_, b_, s_, h_, cash_now, units_now)
display(Markdown(f"### Decision at the close of **{last_dt.date()}** (fills at the next open)"))
display(pd.DataFrame({"value": {"P(SELL)": c_["p"]["SELL"], "P(HOLD)": c_["p"]["HOLD"], "P(BUY)": c_["p"]["BUY"],
    "AMD bull / bear": f"{c_['amd_bull']} / {c_['amd_bear']}", "ICT bull / bear": f"{c_['ict_bull']} / {c_['ict_bear']}",
    "MR bull / bear": f"{c_['mr_bull']} / {c_['mr_bear']}", "RSI14": round(c_["rsi"], 1), "ATR %": round(100 * c_["atr"], 2),
    "extreme volatility": c_["extreme_vol"], "BUY agent": round(b_, 1), "SELL agent": round(s_, 1), "HOLD agent": round(h_, 1),
    "position (units)": round(units_now, 2), "cash USD": round(cash_now, 2), "JUDGE DECISION": dec_, "reason": why_}}))
print(f"Track B P(up) = {pB_hold.p_up.iloc[-1]:.3f} | v2 recommendation = {CFG_V2['selected']}")
''')

md(r'''
## 13.3b Forward update: today's signal on real sessions after the frozen data end
The research data are frozen at 2026-11-20 and nothing above changes. After each new close, `cost_project/cost_forward.py`:
1. downloads the new sessions into `cost_project/data/forward/<date>/`, after checking that every earlier session is **bit-identical** to the frozen file;
2. re-creates the **same** refit at 2026-10-01, whose training rows all have outcomes before 1 Oct, and verifies that it reproduces the locked review predictions;
3. scores the new sessions and writes `results/forward_<date>_summary.json` and `_signals.csv`.

No model is retrained on the new data, and no setting is chosen here. The ledger is not written by this step.
''')

code(r'''
# 13.3b Latest forward update (read from the files written by cost_forward.py)
import glob
FW = sorted(glob.glob(os.path.join(RES, "forward_*_summary.json")))
if not FW:
    print("No forward update yet: the latest signal is the one at the frozen data end (13.3).")
else:
    FS = json.load(open(FW[-1])); FSIG = pd.read_csv(FW[-1].replace("_summary.json", "_signals.csv"), index_col=0, parse_dates=True)
    rp = FS["reproduction"]
    check("forward update re-creates the locked review refit", rp["same_training_rows"] and rp["trackA_max_abs_prob_diff_vs_locked"] < 1e-5
          and rp["trackB_max_abs_prob_diff_vs_locked"] < 1e-12,
          f"max prob. diff A {rp['trackA_max_abs_prob_diff_vs_locked']:.1e}, B {rp['trackB_max_abs_prob_diff_vs_locked']:.0e}")
    old = FSIG.loc[FSIG.index.isin(pA_rev.index)]
    check("forward signals equal the locked review signals on every common date",
          np.allclose(old.p_up.values, pB_rev.loc[old.index, "p_up"].values, atol=1e-12)
          and np.allclose(old[["p_sell", "p_hold", "p_buy"]].values, pA_rev.loc[old.index, ["p_sell", "p_hold", "p_buy"]].values, atol=1e-5),
          f"{len(old)} common sessions")
    pf = FS["pending_forward_signal"]
    display(Markdown(f"### Updated to the close of **{FS['data_end']}** · new session(s): {', '.join(FS['new_sessions'])}"
                     + ("  \n⚠ The latest bar is provisional: it was fetched on the same day and Yahoo may still revise it. Re-run `cost_forward.py` after the next close."
                        if FS["data_report"].get("provisional", FS["data_report"].get("provisional_volume_warning")) else "")))
    display(pd.DataFrame({"value": {
        "decision date (close)": pf["decision_date"], "COST close": f"${pf['close']:,.2f}",
        "headline v2 Buy & Hold": f"{pf['v2_action']} · value ${FS['v2_mark_to_market']['value_at_data_end']:,.0f} "
                                  f"({100 * FS['v2_mark_to_market']['return_since_start']:+.1f}% since 1 Oct)",
        "Track A P(SELL) / P(HOLD) / P(BUY)": " / ".join(pct(x) for x in pf["A_probs_SHB"]),
        "Track A judge": f"{pf['A_judge']} — {pf['A_judge_reason']}",
        "Track B P(up)": f"{pct(pf['B_p_up'])} → target weight {pct(pf['B_target_weight'], 0)}",
        "5-day momentum": f"{pf['momentum5_signal']} (5-day return {100 * pf['momentum5_return']:+.2f}%)"}}))
    new = FSIG[FSIG.new_session].copy()
    new_tab = pd.DataFrame({"P(BUY)": new.p_buy.map(pct), "P(HOLD)": new.p_hold.map(pct), "P(SELL)": new.p_sell.map(pct),
                            "Track B P(up)": new.p_up.map(pct)}, index=new.index.date)
    display(new_tab)
    # main strategy: Track C (LSTM + 4 agents), one continuous portfolio since 1 Oct (written by cost_forward.trackc_forward)
    evf = os.path.join(RES, f"forward_{FS['data_end']}_trackC_events.csv")
    if os.path.exists(evf):
        EVF = pd.read_csv(evf, parse_dates=["decision_date", "fill_date"])
        com = EVF[EVF.decision_date.isin(EV_C["octnov"].decision_date)].set_index("decision_date")
        ref = EV_C["octnov"].set_index("decision_date").loc[com.index]
        check("forward Track C portfolio equals this notebook's Track C re-run on every common decision",
              np.allclose(com.portfolio_after.values, ref.portfolio_after.values, rtol=1e-9) and (com.action == ref.action).all(),
              f"{len(com)} common decisions")
        pc = EVF.iloc[-1]
        if pd.isna(pc.fill_date):
            display(Markdown(f"**Main strategy — Track C at the close of {pc.decision_date:%d %b %Y}:** forecast μ = {pc['forecast_mu_%']:+.3f}% "
                             f"({pc.seed_agree_up:.0%} of 5 seeds up) → strategy **{pc.strategy_signal}** → risk target weight "
                             f"**{pc.risk_target_weight:.0%}** ({pc.risk_reason}) → **{pc.action}** at the next open. "
                             f"Portfolio ${pc.portfolio_before:,.0f} ({100 * (pc.portfolio_before / 1e6 - 1):+.1f}% since 1 Oct)."))
    else:
        print("No Track C forward file yet (written by cost_forward.py since the 1 Dec 2026 switch).")
''')

md(r'''
## 13.4 Decision ledger — `blockchain_ledger.json` (test decisions only)
**Since 1 December 2026 the chain records the main strategy, Track C (LSTM + 4 agents, agent `COST-C-LSTM`), from 1 Oct 2026 until the presentation.**
- Block 0 is `CHAIN_START`. It records the archived v2 Buy & Hold chain (block count, file SHA-256, tip hash) and states that the switch was made after the results were known.
- The Oct–Nov Track C decisions were logged on 1 Dec as late entries (`late_entry: true`). A `REVIEW_END` block closes the window at the 30 Nov close. Later decisions are forward-phase DECISION / FILL blocks written every night by the GitHub Actions job.
- This cell writes nothing. It checks that every Track C block equals this notebook's own re-run of the Track C agents (Part 11e), and that the archived v2 chain is intact.

*History (before 1 Dec 2026):* the file held the decisions of the pre-registered v2 selection (Buy & Hold), one block per session. Each block also records Track A's probabilities and Track B's P(up) **for information only**. Data currently end on 2026-11-20, whose decision fills at the next open, so the last block is the 19 Nov decision; later sessions are appended as real data arrive. The 2021–2026 test log stays in `cost_project/results/A_holdout_FULL_daily_log.csv`; earlier versions of the chain are archived in `AUDIT_BACKUP_20261121/`.

Block format, the same as the original project's `Ledger` class: `index`, `data`, `prev_hash`, `hash = SHA-256(index, data, prev_hash)`. Each `data` holds the date, agent `COST-JUDGE-FULL`, the three probabilities, the signal, the executed action, the quantity, the price, and the portfolio value before and after.

**Safety.**
- The chain is verified first.
- Blocks already in the file are skipped.
- A block that would differ from a stored one stops the cell without writing.
- Non-test blocks and decisions outside the review window are refused.
- The write is atomic, and the chain is verified again afterwards.
''')

code(r'''
BC = os.path.join(ROOT, "blockchain_ledger.json"); FIELDS = ("index", "data", "prev_hash")
def bhash(b): return hashlib.sha256(json.dumps({k: b[k] for k in FIELDS}, sort_keys=True, default=str).encode()).hexdigest()
def chain_valid(ch):
    for i, b in enumerate(ch):
        if b["hash"] != bhash(b): return False, f"block {i} content modified"
        if b["prev_hash"] != (ch[i - 1]["hash"] if i else "0" * 64): return False, f"block {i} link broken"
    return True, "chain valid"
chain = json.load(open(BC, encoding="utf-8")); ok, msg = chain_valid(chain)
check("blockchain_ledger.json valid before writing", ok, f"{len(chain)} blocks")
stray = [b for b in chain if not b["data"].get("phase", "").startswith(("review_test", "forward"))]
check("blockchain contains test decisions only", not stray, f"{len(stray)} non-test blocks")
LEDGER_FROM, LEDGER_TO = "2026-10-01", "2026-11-30"          # review window shown to the professor
rv_blocks = [b for b in chain if b["data"].get("phase", "").startswith("review_test")]
fw_blocks = [b for b in chain if b["data"].get("phase", "").startswith("forward")]
outside = [b for b in rv_blocks if not LEDGER_FROM <= b["data"]["datetime"] <= LEDGER_TO]
check("review-phase blocks are all Oct–Nov 2026 decisions", not outside, f"{len(outside)} review blocks outside the window")
check("forward paper blocks (auto_ledger.py) start at the last review close or later (the 30 Nov decision fills on 1 Dec)",
      all(b["data"]["datetime"] >= LEDGER_TO for b in fw_blocks),
      f"{len(fw_blocks)} forward blocks")
check("review blocks form the start of the chain (the submitted Oct–Nov file is a valid prefix)", chain[:len(rv_blocks)] == rv_blocks)
if chain and chain[0]["data"].get("block_type") == "CHAIN_START":
    # ---- Track C chain (main strategy since 1 Dec 2026) -------------------------------------------------------------
    cs = chain[0]["data"]; rc_ = cs["replaces_chain"]
    check("chain starts with the Track C CHAIN_START block, and the post-hoc switch is disclosed",
          cs["agent_id"] == "COST-C-LSTM" and "post-hoc" in cs["disclosure"], cs["logged_at_utc"])
    ARCH = os.path.join(ROOT, "ledger_archive", "v2_buyhold", "blockchain_ledger.json")
    old = json.load(open(ARCH, encoding="utf-8")); old_sha = hashlib.sha256(open(ARCH, "rb").read()).hexdigest()
    check("archived v2 Buy & Hold chain is valid and identical to the hashes recorded in CHAIN_START",
          chain_valid(old)[0] and old_sha == rc_["file_sha256"] and old[-1]["hash"] == rc_["tip_hash"] and len(old) == rc_["blocks"],
          f"{len(old)} blocks, sha {old_sha[:16]}…")
    btype_ = lambda dd: dd.get("block_type", "DECISION+FILL")
    led = {b["data"]["datetime"]: b["data"] for b in chain if btype_(b["data"]) in ("DECISION+FILL", "FILL")}
    check("every ledger block belongs to Track C", all(b["data"]["agent_id"] == "COST-C-LSTM" for b in chain))
    ref = EV_C["octnov"]                               # Part 11e: Track C agents re-run in this notebook (locked review run)
    rows, bad = [], []
    for r in ref.itertuples():
        dd = str(r.decision_date.date()); L_ = led.get(dd)
        if L_ is None:
            continue
        same = (L_["action"] == r.action and abs(L_["portfolio_after"] - round(r.portfolio_after, 2)) < 0.011
                and abs(L_["units_held"] - round(r.units_after, 6)) < 1e-6)
        rows.append(same)
        if not same: bad.append(dd)
    check("ledger Track C blocks equal this notebook's re-run of the Track C agents (action, shares, value)",
          bool(rows) and not bad, f"{len(rows)} common decisions" + (f", mismatch {bad[:5]}" if bad else ""))
    ends = [b["data"] for b in chain if btype_(b["data"]) == "REVIEW_END"]
    if ends:
        FWs = sorted(glob.glob(os.path.join(RES, "forward_*_summary.json")))
        fin_tab = json.load(open(FWs[-1]))["review_window_all_strategies"]["Track C · LSTM + 4 agents"]["final_usd"]
        check("REVIEW_END = Track C value at the 30 Nov close (equals the all-strategy review table)",
              abs(ends[0]["final_value_usd"] - round(fin_tab, 2)) < 0.011, f"${ends[0]['final_value_usd']:,.2f}")
    late = sum(1 for b in chain if b["data"].get("late_entry"))
    display(Markdown(f"**Track C chain:** {len(chain)} blocks · {len(rv_blocks)} review-phase (of which {late} late entries logged on "
                     f"{cs['logged_at_utc'][:10]}) · {len(fw_blocks)} forward-phase · archived v2 chain {rc_['blocks']} blocks."))
    bl = pd.DataFrame([b["data"] for b in chain[1:]])
    display(Markdown(f"**Actions:** {bl.action.value_counts().to_dict()}"))
else:
    # ---- chain not switched yet: pre-registered v2 Buy & Hold (original checks) ----------------------------------------
    key = lambda dd: (dd.get("asset", "QNT"), dd["agent_id"], dd["datetime"]); existing = {key(b["data"]): b["data"] for b in chain}
    model_version = (f"cost-v2-buyhold | trackA mlp-lb{CFG_A['lookback']}-dr{CFG_A['dropout']}-l2{CFG_A['l2']}-lr{CFG_A['lr']} "
                     f"+ trackB {CFG_B['model']}-d{CFG_B['param']}, refit 2026-10-01")
    log_off = pd.read_csv(os.path.join(RES, "octnov_v2_daily_log.csv"), parse_dates=["decision_date", "fill_date"])   # headline, USD 1M cash on 1 Oct
    check("v2 decision log matches the reproduced v2 portfolio", np.allclose(log_off.portfolio_after.values, eq_v2.iloc[1:].values, rtol=1e-12))
    new = []
    for r in log_off.itertuples():
        new.append({"datetime": str(r.decision_date.date()), "agent_id": "COST-V2-SELECTED", "asset": "COST",
                    "phase": "review_test_2026-10-01_2026-11-30", "strategy": "v2 pre-registered selection: Buy&Hold (target weight 1.0)",
                    "fill_date": str(r.fill_date.date()), "action": r.action, "quantity": round(float(r.quantity), 6),
                    "price": round(float(r.price), 6), "units_held": round(float(r.units), 6), "cash": round(float(r.cash), 2),
                    "portfolio_before": round(float(r.portfolio_before), 2), "portfolio_after": round(float(r.portfolio_after), 2),
                    "model_views_info_only": {"trackA_probs": {"SELL": round(float(r.trackA_p_sell), 6), "HOLD": round(float(r.trackA_p_hold), 6),
                                                               "BUY": round(float(r.trackA_p_buy), 6)}, "trackB_p_up": round(float(r.trackB_p_up), 6)},
                    "model_version": model_version, "data_sha256": REPORT["COST"]["sha256"],
                    "note": "hypothetical paper test, USD 1M cash on 2026-10-01, not live"})
    new = [x for x in new if LEDGER_FROM <= x["datetime"] <= LEDGER_TO]
    check("first ledger decision is a BUY from USD 1M cash", bool(new) and new[0]["portfolio_before"] == INITIAL and new[0]["action"] == "BUY",
          f"{new[0]['datetime']}: ${new[0]['portfolio_before']:,.0f} → BUY {new[0]['quantity']:,.2f} shares")
    added = skipped = 0
    for dd_ in new:
        k = key(dd_)
        if k in existing:
            if json.loads(json.dumps(existing[k], default=str)) != json.loads(json.dumps(dd_, default=str)):
                raise RuntimeError(f"ledger holds a DIFFERENT record for {k} - stop, nothing written")
            skipped += 1; continue
        b = {"index": len(chain), "data": dd_, "prev_hash": chain[-1]["hash"] if chain else "0" * 64}; b["hash"] = bhash(b)
        chain.append(b); existing[k] = dd_; added += 1
    if added and SYNC_DECISION_LEDGER:
        with open(BC + ".tmp", "w") as f: json.dump(chain, f, indent=2, default=str)
        os.replace(BC + ".tmp", BC)
    elif added:
        print(f"read-only mode: {added} review decisions are not in the file and were NOT written")
        added = 0
    chain = json.load(open(BC)); ok, msg = chain_valid(chain)
    check("blockchain_ledger.json valid after sync", ok, f"{len(chain)} blocks | added {added}, already present {skipped}")
    bl = pd.DataFrame([b["data"] for b in chain])
    display(Markdown(f"**Ledger content:** {len(bl)} decisions, {bl.datetime.min()} → {bl.datetime.max()} | actions: {bl.action.value_counts().to_dict()}"))
    display(pd.DataFrame(chain[-3:])[["index", "prev_hash", "hash"]].assign(prev_hash=lambda x: x.prev_hash.str[:16] + "…", hash=lambda x: x.hash.str[:16] + "…"))
# tamper-evidence demonstration on an in-memory COPY (the file is not touched)
demo = json.loads(json.dumps(chain[:5])); demo[2]["data"]["quantity"] += 1
check("tamper test: editing one block is detected", not chain_valid(demo)[0], chain_valid(demo)[1])
''')

md(r'''
## 13.5 Project ledger — `project_ledger.json` (history)
The project's own `project_ledger.Blockchain` class records:
- every COST artifact as a `FILE` event: the data, code, frozen configurations, results and this notebook. A snapshot of each version goes to `ledger_snapshots/`; unchanged files are skipped automatically.
- every milestone as a `STEP` event, written **once**, keyed by `step_key`.
''')

code(r'''
PL = pl.Blockchain(os.path.join(ROOT, "project_ledger.json")); check("project ledger valid before logging", PL.is_valid()[0])
files = ["cost_project/data/COST_1D.csv", "cost_project/data/SPX_1D.csv", "cost_project/data/data_report.json",
         "cost_project/fetch_cost_data.py", "cost_project/cost_pipeline.py", "cost_project/cost_v2.py",
         "cost_project/frozen/config_A.json", "cost_project/frozen/config_B.json", "cost_project/frozen/config_v2.json",
         "cost_project/frozen/HOLDOUT_LOCK.json", "cost_project/results/summary_confirm.json",
         "cost_project/results/summary_holdout.json", "cost_project/results/summary_holdout_v2.json",
         "COST_Research_Pipeline.ipynb", "AUDIT_NOTES.md"]
if LOG_PROJECT_LEDGER:
    logged = [f for f in files if os.path.exists(f) and PL.log_file(f, note="COST project")]
    print("files logged (new or changed):", logged or "none - all unchanged since the last log")
    done = {b.data.get("step_key") for b in PL.chain if b.event_type == "STEP"}
    steps = [("cost_notebook_v2", "COST final-project notebook rewritten: full documented pipeline with live reproduction checks", {"cells": "see notebook"})]
    for k_, text, extra in steps:
        if k_ not in done: PL.add_event("STEP", {"step_key": k_, "text": text, **extra}); print("STEP added:", k_)
else:
    print("read-only mode: project_ledger.json verified, nothing logged (set COST_LOG_PROJECT_LEDGER=1 to log)")
PL = pl.Blockchain(os.path.join(ROOT, "project_ledger.json")); ok, msg = PL.is_valid()
check("project ledger valid after logging", ok, f"{len(PL.chain)} blocks")
ev = pd.DataFrame([{"index": b.index, "time (UTC)": b.timestamp, "type": b.event_type,
                    "what": b.data.get("text") or b.data.get("note") or b.data.get("file") or b.data.get("project")} for b in PL.chain])
display(Markdown("**Most recent project-ledger events:**")); display(ev.tail(12))
''')

# ===================================================================================== PART 14
md(r'''
---
# Part 14 — Integrity checklist, limitations and conclusions
## 14.1 Integrity checklist (this run)
Every `check(...)` executed in this notebook is listed below. **Any failure would have stopped the notebook.**
''')

code(r'''
CL = pd.DataFrame(CHECKS); CL.index = range(1, len(CL) + 1)
with pd.option_context("display.max_rows", 200, "display.max_colwidth", 120): display(CL)
print(f"{(CL.result == 'PASS').sum()} / {len(CL)} checks passed")
''')

md(r'''
## 14.2 Limitations and open risks
1. **Single asset and a single strong uptrend.**
   - COST rose about 15–21% a year in every window, which makes buy-and-hold an unusually hard benchmark.
   - The conclusions may not transfer to other stocks. The proposed next step is to run the **frozen** pipeline unchanged on similar stocks (Walmart, Procter & Gamble) as an out-of-sample robustness test.
2. **Daily bars only.** The simulator assumes the stop executes at min(open, stop). Real intraday paths and queue priority are not modelled.
3. **Costs.** 0.15% per side is conservative for COST. Lower real costs would help Track B the most, but it would still fail on accuracy.
4. **The final test is not perfectly blind.** The author had seen COST's price chart, and the general fact that COST rose strongly from 2021 to 2025 was known. Neither entered any selection, which used only data up to 2015 (and up to 2020 for v2), but the disclosure is made.
5. **Multiple testing.** Two tracks, three modes and several benchmarks were reported. Track A's shuffle result is not corrected for this.
6. **Environment.** The run used Python 3.14 with a TensorFlow release candidate (2.22.0rc0). Bit-exact reproduction of the neural networks on other versions is not guaranteed; tree models and simulators are fully deterministic.

## 14.3 Conclusions
- **Methodology** (the main contribution):
  - fully causal features, proved by test;
  - explicit purging of every label by its outcome date;
  - all tuning on early data only, and a pre-registered protocol;
  - a final test run once and locked;
  - realistic execution with costs;
  - reproducibility proofs, and tamper-evident ledgers for both decisions and project history.
- **Findings:**
  - Daily direction of COST is **not predictable** from 61 standard technical, structural and market features: no model, baseline tier or design beat simple baselines on accuracy.
  - **Risk management, not prediction, creates the measurable effect.** The multi-agent Track A cut the worst drawdown from −31% to −12% at the cost of about 60% of the upside.
  - The pre-registered v2 selection chose **buy-and-hold**, which is the honest recommendation for this asset over this period.
  - **Main strategy since 1 Dec 2026: Track C (LSTM + 4 agents)**, chosen by the project owner after the results were known (post-hoc). In the review window it bought on 2 Oct and held, so it matched buy & hold. Its forecasts showed no skill in the long tests, so its result reflects COST's rise, not prediction.
- **Status.** Forward paper decisions of Track C are appended to `blockchain_ledger.json` every weekday night by the GitHub Actions job and evaluated against the kill-switch limits in §13.2. They are hypothetical, not live trading.

---
*End of notebook.*
''')

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "COST_Research_Pipeline.ipynb"))
print("cells:", len(C), "| markdown:", sum(c.cell_type == "markdown" for c in C), "| code:", sum(c.cell_type == "code" for c in C))
