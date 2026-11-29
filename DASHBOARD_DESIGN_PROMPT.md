# Prompt — Build a research & decision dashboard (same design logic, different look)

> Paste everything below the line into a fresh Claude Code session in the **new** project.
> Replace every `{PLACEHOLDER}` first. This prompt describes *how* the COST dashboard was designed
> (`dashboard.py`, Streamlit + Plotly, ~1,700 lines) and asks for the **same functions and honesty rules**
> with a **deliberately different layout and visual identity**, so the two projects do not look alike.

---

## 0. Context

You are building a **read-only** interactive dashboard for a leakage-free stock-prediction research project on
**{ASSET_NAME} ({TICKER})**. The research pipeline already exists and has written its outputs to disk:
`{RESULTS_DIR}` (executed result JSON/CSV: equity curves, daily probabilities, decision logs, metrics),
`{FROZEN_DIR}` (frozen configs and lock files), `{DATA_DIR}` (price CSV + data report with SHA-256),
`{DECISION_LEDGER}.json` and `{PROJECT_LEDGER}.json` (hash-chained ledgers).

Before writing code: list those directories, open each result file once, and write down the exact keys you will
read. If a file the dashboard needs is missing, **stop and tell me which one** — never invent data or defaults.

Stack: Python, Streamlit (`layout="wide"`), Plotly `graph_objects`, pandas/numpy. Single file `dashboard.py`
plus a smoke test `tests/dashboard_smoke.py` (streamlit `AppTest` — runs the app headless and fails on any exception
in any view).

## 1. Non-negotiable behaviour (keep exactly as in the original)

1. **Read-only.** The dashboard never trains, re-tunes, refits or writes files. Live computations are limited to:
   model-free rules (e.g. N-day momentum, Donchian, SMA-vol-target position paths), metrics on stored equity curves,
   and hash-chain verification. State this in the module docstring.
2. **Honesty labelling.** Every view carries a visible "Hypothetical backtest — not live trading" badge. Each
   evaluation window is labelled (e.g. "Out-of-sample · run once, locked"). Never describe results as live.
3. **Pre-registered headline.** The headline strategy is the one fixed in `{FROZEN_DIR}/config.json` *before* the
   test — not the best performer. KPIs lead with it; the "best in period" is mentioned separately.
4. **Baselines everywhere.** Each accuracy is shown next to its naive baseline (majority class / "always up");
   each strategy next to buy & hold. Low-sample windows get an explicit "very noisy" caveat.
5. **Integrity verified at load.** Recompute every ledger block hash (SHA-256 of canonical JSON, `sort_keys=True`,
   excluding the hash field) and check `prev_hash` links; show VALID/BROKEN status pills. Show lock-file presence
   and the data SHA-256 prefix + row count + end date.
6. **Caching** with `@st.cache_data`, keyed on file `mtime` so updated results reload automatically.
7. Costs: show the cost model ({FEE}% fee + {SLIP}% slippage per side, fills at next open) wherever returns appear.

## 2. Global controls (same functions, new placement)

The original used a left **sidebar** with: evaluation-window radio, starting-capital number input (results scale
linearly because costs are proportional), "Value ($) / Return (%)" units toggle, a date-range select-slider that
**rebases** all curves to the sub-period start, then integrity pills and a protocol summary.

**In the new project, do NOT use a sidebar.** Put the controls in a **sticky top command bar** (one row:
window selector as segmented control · capital · units · period slider), and move integrity + protocol into a
collapsible **"Trust panel"** drawer/expander on the right of the header. Every chart, KPI and table must respond
to these controls.

## 3. Views (same content, re-organised)

The original had 9 horizontal tabs: Overview · Strategy arena · Model map · Strategy guide · Model insights ·
Decision inspector · Ledger & integrity · Live signal · Methodology.

**New structure — 5 sections via a vertical navigation radio rendered as a left rail of icon+label buttons
(or `st.navigation` multipage), not `st.tabs`:**

### A. "Briefing" (replaces Overview)
- **Status banner** for the active investment window (running / closed, with final value if closed).
- **KPI band**: headline final value, return, annualised Sharpe, max drawdown, trades + total costs, accuracy vs
  baseline. Original: 6 equal white cards with a 4 px coloured left stripe. **New: a bento grid** — one large hero
  tile (headline value with a sparkline inside it), and 4–5 smaller tiles in a 2×3 arrangement; colour accent as a
  **top border or tinted background**, not a left stripe.
- **Equity chart** with multi-select strategy chips (default: headline, model tracks, one rule baseline).
  Keep the two good ideas: (a) **direct end-of-line labels** instead of a legend, with collision avoidance
  (sort by end value, push apart by a minimum gap, coloured dot + ink text); (b) optional **replay mode**
  (Plotly frames, ~80 steps, Play/Pause). Range buttons (6M/1Y/3Y/All) on long windows.
- **Leaderboard** of returns in period. Original: horizontal bar chart beside the equity chart.
  **New: a ranked table with inline bar cells** (`st.dataframe` `ProgressColumn`) placed *below* the chart.
- **Drawdown** (headline filled to zero) and **market exposure** (step lines, share of equity invested).
  New: put them as two stacked small-multiple panels sharing the x-axis (`make_subplots`, shared_xaxes).
- **Key findings**: 4–5 numbered sentences generated from the numbers (never hard-coded values), including the
  "stayed in cash / weak skill / luck test" style caveats where the data supports them.

### B. "Strategies" (merges Strategy arena + Strategy guide)
- Family filter chips (Headline / Model track / Baseline / Rule); summary tiles (count, best, headline rank).
- Full comparison table: return, Sharpe, max DD, trades, exposure, costs — with column formats.
- Portfolio paths with end labels; **investment heatmap** (strategy × date, invested vs cash; decision at close →
  position from next open).
- Per-strategy explainer: pick a strategy → plain-language rule, parameters table, its curve vs buy & hold,
  its position path. New: render this as a **master–detail split** (list on the left, detail on the right).
- Expanders for secondary experiments (e.g. sequence model track, long-history rule tournament with
  selection / qualification / final-test columns and the warning "a strategy that looks good only on the test is
  not adopted").

### C. "Models" (merges Model map + Model insights)
- **Model map**: original was an HTML/CSS org-chart tree (dark root node, 4 branches, child nodes with metric
  chips green/red). **New: draw it as a left-to-right flow / Sankey-like pipeline** (data → features → models →
  agents/judge → portfolio) using inline SVG or Plotly shapes, with the same metric chips on nodes.
- Accuracy vs naive baseline (bar + black tick marker for baseline); validation results that selected the models.
- Daily belief chart: stacked-area class probabilities (SELL/HOLD/BUY) for the classifier; P(up) line for the
  binary model with correct/wrong call markers.
- Calibration plot (predicted vs realised up-rate, with diagonal), confusion-matrix heatmap (row-normalised),
  per-year accuracy / balanced accuracy with baseline dotted lines, full metric tables in an expander.
- Architecture, feature groups/descriptions, walk-forward refit table, validation search table, and a
  **live leakage audit** table (✔ PASS / ✘ FAIL per check).

### D. "Decisions & ledger" (merges Decision inspector + Ledger + Live signal)
- **Inspector**: a date slider → that day's class probabilities, positions after the decision, "what happened
  next" (next-open fill, next-day return, was the call right), and price context ±N days with SMA and a marker.
- **Live signal card** for the latest pending decision ("decision at the close of {date} → executes at next open"):
  probability bars + a gauge for P(up); signal history since the window start with new sessions highlighted.
- Price chart with execution markers (BUY/SELL/STOP colours), filterable decision log table + **CSV download**.
- **Hash-chain view**: one bar per block coloured valid/broken, plus a "tamper demo" expander that modifies a
  block **in memory only** and shows the chain break from that block onward.

### E. "Method" (replaces Methodology)
- Research **timeline** (horizontal Gantt of Train / Validation / Confirmation / Final test / Review windows).
- Leakage controls, execution & cost model, glossary, recent project-ledger events, data provenance.

## 4. Visual identity — must differ from the original

The original identity (do **not** reuse): warm off-white surface `#f7f7f5`, white panels, 1 px `#e6e5e0` borders,
12–14 px radii, Inter/Segoe UI, ink `#0b0b0b`, accent blue `#2a78d6`, series palette
blue/orange/green/amber/pink, emoji tab icons, pill badges with tinted backgrounds, cards with hover lift.

**New identity (pick one direction and apply it consistently via a single design-token block at the top):**
- *Option 1 — "Terminal dark"*: near-black slate surface (e.g. `#0f1419`), panels `#161c24`, hairline borders,
  monospace numerals (JetBrains Mono / IBM Plex Mono) for all figures, sans (IBM Plex Sans) for text,
  teal/violet/amber series palette, square-ish 4–6 px radii, no shadows.
- *Option 2 — "Editorial light"*: cool white, serif headings (e.g. Source Serif), sans body, thin rules instead of
  boxed cards, generous whitespace, a single strong accent (deep green or crimson) with a muted grey series set.

Rules for either option:
- All colours, fonts, radii and spacing come from one token dict; the Plotly base figure function reads the same
  tokens (paper/plot background, grid colour, font, unified hover, hover label style).
- Series colours are **fixed per strategy** across every chart (one `COL` dict); ablations / secondary series use
  dashed or dotted lines; action colours (BUY/SELL/STOP/HOLD) are a separate fixed dict.
- Check contrast of each series colour against the chosen background (WCAG ≥ 3:1 for lines, 4.5:1 for text).
- Use text/icon labels in navigation instead of emoji.
- Number formatting helpers: `usd()` ($1.23M / $12,345), `pct()`, signed `spct()`, `num()`, all returning "—" for NaN.
  Tabular numerals for KPIs and tables.

## 5. Build order and checks

1. Inventory files and keys (report to me before coding).
2. Tokens + CSS + Plotly base figure + formatters + KPI/tile component.
3. Data loaders (cached on mtime) and ledger verification.
4. Global controls → period slicing/rebasing → shared state (`E`, positions, probabilities, log, metrics dict).
5. Views A → E, one at a time; after each, run the smoke test.
6. Smoke test must exercise every view and every evaluation window, plus the sub-period and "Return (%)" modes.
7. Final report: what is shown, which files it reads, test command and its actual output. Label anything not
   executed as *proposed*. Do not claim profitability; the dashboard presents hypothetical backtests.

Run with: `python -m streamlit run dashboard.py`
