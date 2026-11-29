# Prompt — Rebuild the COST dashboard LAYOUT in another project

> Paste everything below the line into the new project's Claude Code session. Replace `{PLACEHOLDERS}`.
> This describes the layout of `dashboard.py` (Streamlit + Plotly): the shell, sidebar, header, tabs, buttons,
> KPI cards, grids and styling, so the new dashboard *looks and is arranged the same way*. The content in each
> tab should come from the new project's own data. Don't copy COST numbers or labels.

---

## 0. Ground rules

- Stack: Python, **Streamlit** (`layout="wide"`, `initial_sidebar_state="expanded"`), **Plotly graph_objects**, pandas.
  Single file `dashboard.py` and a headless smoke test `tests/dashboard_smoke.py` (`streamlit.testing.v1.AppTest`)
  that opens every tab and fails on any exception.
- Read-only: the dashboard only reads result files. Before coding, list `{RESULTS_DIR}` and write down the exact keys
  you will read. If a file is missing, stop and tell me which one. Never invent data.
- Load data with `@st.cache_data`, keyed on the file's `mtime` so new results reload on their own.

## 1. Page shell

```
st.set_page_config(page_title="{TICKER} · Research & Decision Dashboard", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")
```

Inject one `<style>` block with `st.markdown(..., unsafe_allow_html=True)`. Palette constants at the top of the file:

| token   | value     | use |
|---------|-----------|-----|
| SURFACE | `#f7f7f5` | app background (`.stApp`) |
| PANEL   | `#ffffff` | cards, header, sidebar, chart backgrounds |
| INK     | `#0b0b0b` | headings, values |
| INK2    | `#52514e` | body text, labels |
| MUTED   | `#8a8984` | secondary text, connectors |
| GRID    | `#e6e5e0` | borders, gridlines |
| ACCENT  | `#2a78d6` | eyebrow text, primary series |

Series colours, one fixed colour per strategy/model used everywhere (lines, KPI accent bars, swatches):
benchmark `#2a78d6`, model A `#eb6834`, model B `#1baf7a`. Action colours: BUY `#1baf7a`, SELL `#eb6834`,
STOP `#c0392b`, HOLD `#b8b7b1`.

Global CSS:
- `.block-container { padding-top:1.3rem; padding-bottom:2rem; max-width:1560px; }`
- Font `"Inter","Segoe UI",system-ui,sans-serif`; headings in INK with `letter-spacing:-0.01em`.
- Sidebar: `section[data-testid="stSidebar"] { background:PANEL; border-right:1px solid GRID; }`
- Tab labels: `div[data-testid="stTabs"] button p { font-size:.93rem; font-weight:600; }`
- Section titles inside tabs are always `st.markdown("##### Title")` (h5), never bigger.

## 2. Sidebar (top to bottom)

```
┌──────────────────────────────┐
│ ### 📈 {TICKER} · {NAME}     │  st.markdown("###")
│ caption: exchange · bar type │  st.caption
│                              │
│ Evaluation window  (radio)   │  st.radio, 2-3 windows, each with help=
│ ( ) Review test              │
│ ( ) Final test               │
│ ( ) Confirmation             │
│ Starting capital (USD)  [  ] │  st.number_input, step 50_000, help=
│ Chart units [Value $|Ret %]  │  st.segmented_control, default "Value ($)"
│ Period  ●━━━━━━━━━━━━●       │  st.select_slider over the window's dates (range),
│ caption if sub-period chosen │    format "%d %b %Y"; rebases all values
│ ──────────────────────────── │  st.markdown("---")
│ **Integrity (verified at load)**
│ Decision ledger [VALID · n]  │  status pills (.pill.ok / .pill.bad)
│ Project ledger  [VALID · n]  │
│ Final lock [LOCKED] Review [LOCKED]
│ caption: data SHA-256 prefix · rows · end date
│ ──────────────────────────── │
│ Protocol (small .note block):│  train / validation / test dates, costs,
│ dates, costs, fill rule      │  fill rule ("fills at next open")
└──────────────────────────────┘
```

The sidebar is built in two `with st.sidebar:` blocks. The window/capital/units controls come first, then data loads
for the chosen window, then the period slider (it needs that window's dates), then integrity and protocol.
Everything below in the main area uses the sliced period.

## 3. Main area: header card, then tabs

Header: one HTML block, `.hdr` (flex, `justify-content:space-between; align-items:flex-end; wrap`, PANEL background,
1px GRID border, `border-radius:14px`, padding `1rem 1.25rem`):

```
┌────────────────────────────────────────────────────────────────────────────────────┐
│ FINAL PROJECT · LEAKAGE-FREE PREDICTION BOT   (eyebrow: ACCENT, .75rem, 700, caps) │
│ {TICKER} — Research & Decision Dashboard      (title: 1.7rem, 750)                 │
│ models · window name · start → end date · start capital, costs included  (.9rem)   │
│                                    [Out-of-sample · locked] [Hypothetical backtest] │ ← pills info + warn
└────────────────────────────────────────────────────────────────────────────────────┘
```

Then one tab row via `st.tabs([...])` with emoji-prefixed labels (adapt names to the new project):

`🏠 Overview · 🏁 Strategy arena · 🌳 Model map · 🧭 Strategy guide · 🧠 Model insights · 🔎 Decision inspector · ⛓️ Ledger & integrity · 📡 Live signal · 📚 Methodology`

## 4. Reusable components (build these first)

**KPI card** `kpi(col, label, value, delta="", acc=None)` renders HTML into a column:
```
.kpi  { PANEL bg; 1px GRID border; radius 12px; padding .8rem 1rem; height:100%; position:relative; overflow:hidden;
        transition: box-shadow .15s, transform .15s }
.kpi:hover { box-shadow:0 4px 14px rgba(0,0,0,.06); transform:translateY(-1px) }
.kpi::before { 4px coloured bar on the left edge, colour = var(--acc) (the series colour) }
.kpi .l  label: INK2, .74rem, uppercase, letter-spacing .05em, 600
.kpi .v  value: INK, 1.5rem, 750, font-variant-numeric: tabular-nums
.kpi .d  delta/comparison line: MUTED, .79rem   e.g. "Buy & hold +4.2%" or "baseline 52.1%"
```
KPI rows are `c = st.columns(N)` (6 on Overview, 4–5 elsewhere), then `st.write("")` as a spacer.

**Pills** `.pill` (radius 999px, .74rem, 600, 1px border): variants `ok` green `#0f7a52/#bfe6d6/#f1faf6`,
`bad` red `#a5281b/#f1c6c0/#fdf3f2`, `info` blue `#1d5fae/#c9dcf3/#f2f7fd`, `warn` amber `#8a5a00/#f0dcaa/#fdf8ec`.

**Card** `.card` (PANEL, GRID border, radius 12px, padding 1rem 1.15rem) with an optional `h6` title in small caps.
**Note** `.note` (INK2, .86rem, line-height 1.55) for explanatory text. **Swatch** is a 0.7rem coloured square before a series name.

**Flow diagram** `.flow` is a row of `.box` tiles (blue tint; `.alt` peach, `.out` green) joined by `→` `.arr`. Use it for pipelines.

**Tree** `.tree/.troot/.tbranches/.thead/.tkids/.tnode`: a dark root node, a 4-column grid of branches joined by
2px connector lines, each child node a card with a coloured left border and `.chip` metric tags (`.chip.up` green, `.chip.down` red).

**Chart base** `base_fig(h=420, ytitle=None, yfmt=None)`: PANEL paper/plot bg, margins `l=10 r=10 t=30 b=10`,
`hovermode="x unified"`, horizontal legend at `y=1.1`, no x-grid, y-grid in GRID, no zero line.
**End labels** `end_labels(fig, items, fmt)`: a dot and a bold name and value at the right end of each line, with
collisions pushed apart. The legend is hidden on line charts that use it. Headline series line width 2.4, others 2.
Always `st.plotly_chart(f, width="stretch")`.

Formatters: `pct`, `spct` (signed), `num`, `usd` (shows `$1.23M` at 1M and above). Each one returns `"—"` for NaN.

## 5. Tab layouts (grid recipes)

**🏠 Overview**
1. Status banner (`st.success` / `st.info`) about whether the window is still running.
2. KPI row: `st.columns(6)` with final value, return, Sharpe, max drawdown, trades/exposure, accuracy vs baseline.
3. `st.pills("Strategies on the charts", ..., selection_mode="multi")` to toggle series.
4. `l, r = st.columns([2.2, 1])`. Left: a sub-row `st.columns([3,1])` holding the title and a `st.toggle("▶ Replay mode")`,
   then the portfolio-value chart with end labels. Right: "Leaderboard · return in period" (a horizontal bar or a small table).
5. `l, r = st.columns([2.2, 1])`: drawdown-from-peak chart on the left, market-exposure chart on the right.
6. "Key findings": a list of `.card` notes.

**🏁 Strategy arena**: a `[3,2]` intro row, a KPI row of 5, portfolio paths, a position timeline
("decision at the close → position from the next open"), and secondary studies inside collapsed `st.expander`s.

**🌳 Model map**: the tree component (root = project, 4 branches = model families, nodes with metric chips).

**🧭 Strategy guide / 🧠 Model insights**: "Comparison of every model" table, then `st.columns(2)`
(accuracy vs naive baseline with a black tick, validation results). Then a KPI row of 5, `st.columns([1, 1.25])`
(position held, architecture), risk-vs-return scatter, and monthly/yearly return bars. Full tables go in an expander.
Small switches use `st.radio(..., horizontal=True, label_visibility="collapsed")`.

**🔎 Decision inspector** has a step-through navigation bar:
```
b1, b2, b3, b4 = st.columns([1, 1, 1, 5])
[⏮ First] [◀ Previous] [Next ▶]  ●━━━━━━━━ date select_slider (label collapsed) ━━━━━━━━●
```
Buttons use `width="stretch"`. Previous/Next are `disabled` at the ends. State lives in `st.session_state["insp_day"]`,
which is shared with the slider's `key`. Below the bar: one `.note` line ("Decision at the close of X using data up to
that close only → executed at the open of Y"), a KPI row of 4, and `st.columns([1.1, 1, 1])` with probabilities,
positions after the decision, and what happened next. Last comes a full-width price context chart.

**⛓️ Ledger & integrity**: a KPI row of 5, a price chart with BUY/SELL markers, then `st.columns([1, 3])`. The left
column holds filters (`st.multiselect("Action")` and `st.text_input("Search (date or hash prefix)")`). The right column
holds `st.dataframe(..., hide_index=True, height=380)` with `ProgressColumn` for probabilities, `NumberColumn` with
`$` formats, and a `st.download_button("⬇ Download filtered … (CSV)")` underneath. After that, "Hash-chain verification"
in `st.columns([1.4, 1])`: a 140px-high strip of green/red bars (one per block) and a `.card` explainer with a
`st.button("🔁 Re-verify now")` that clears the cache and calls `st.rerun()`. Last, an expander "Try it: tampered block
(in memory only)" with a slider.

**📡 Live signal**: a KPI row of 5, `st.columns(2)` with the latest signal and a signal history chart that highlights new sessions.

**📚 Methodology**: a research timeline, then `st.columns(2)` × 2: leakage controls / execution & cost model, and
glossary / walk-forward refits, followed by recent project-ledger events and data provenance.

## 6. Conventions to keep

- Every view shows a "Hypothetical backtest — not live trading" pill, and every result sits next to its baseline / buy & hold.
- Every interactive widget has a `help=` tooltip that explains what it does.
- Use proportions in `st.columns`, not equal splits: `[2.2,1]` for chart + side panel, `[1,3]` for filters + table, `[1,1,1,5]` for button bar + slider.
- All tabs read the same sliced-period variables, so changing the sidebar updates every tab.
- Finish with the smoke test passing for every tab and every evaluation window. Report what you actually ran.
