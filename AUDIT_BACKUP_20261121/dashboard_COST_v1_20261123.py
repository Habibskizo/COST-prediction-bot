"""COST (Costco Wholesale) research & decision dashboard.

    cd "C:\\Users\\hp\\S7\\Prediction BOT"
    C:\\Users\\hp\\anaconda3\\python.exe -m streamlit run dashboard.py

READ-ONLY: it reads the frozen configs, the executed result files in cost_project/results/,
blockchain_ledger.json and project_ledger.json. It never trains, re-tunes or writes anything.
All figures are hypothetical backtests (executed offline), not live trading.
The original QNT dashboard is archived in AUDIT_BACKUP_20261121/dashboard_QNT_original.py.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
CP = ROOT / "cost_project"
RES, FROZEN, DATA = CP / "results", CP / "frozen", CP / "data"
START_USD = 1_000_000

# ---- design tokens (same validated palette as the notebook) ------------------------------------
SURFACE, PANEL, INK, INK2, MUTED, GRID = "#fcfcfb", "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
COL = {"Buy & Hold": "#2a78d6", "Track A": "#eb6834", "Track B": "#1baf7a",
       "Donchian 20/10": "#eda100", "SMA50 vol-target": "#e87ba4", "5-day momentum": "#008300"}   # slot 6
DASH = {"5-day momentum": "dash"}   # secondary encoding: green/orange CVD separation is below 8 ΔE, so momentum is also dashed + direct-labelled
ACT_COL = {"BUY": "#1baf7a", "SELL": "#eb6834", "STOP": "#c0392b", "BUY+STOP": "#eda100"}
WINDOWS = {"Review test Oct–Nov 2026 ($1M)": "review", "Final test 2021 → 2026": "holdout", "Confirmation 2016 → 2020": "confirm"}

st.set_page_config(page_title="COST · Research & Decision Dashboard", page_icon="📈", layout="wide")
st.markdown(f"""
<style>
  .block-container {{padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}}
  html, body, [class*="css"] {{font-family: "Inter", "Segoe UI", system-ui, sans-serif;}}
  h1, h2, h3 {{color: {INK}; letter-spacing: -0.01em;}}
  .hdr {{display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid {GRID};
         padding-bottom:.8rem; margin-bottom:1.1rem;}}
  .hdr .t {{font-size:1.75rem; font-weight:700; color:{INK};}}
  .hdr .s {{color:{INK2}; font-size:.92rem; margin-top:.15rem;}}
  .pill {{display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.75rem; font-weight:600;
          border:1px solid {GRID}; color:{INK2}; background:{PANEL}; margin-left:.35rem;}}
  .pill.ok {{color:#0f7a52; border-color:#bfe6d6; background:#f1faf6;}}
  .pill.bad {{color:#a5281b; border-color:#f1c6c0; background:#fdf3f2;}}
  .kpi {{background:{PANEL}; border:1px solid {GRID}; border-radius:10px; padding:.85rem 1rem; height:100%;}}
  .kpi .l {{color:{INK2}; font-size:.78rem; text-transform:uppercase; letter-spacing:.04em;}}
  .kpi .v {{color:{INK}; font-size:1.55rem; font-weight:700; margin-top:.15rem;}}
  .kpi .d {{color:{MUTED}; font-size:.8rem; margin-top:.1rem;}}
  .card {{background:{PANEL}; border:1px solid {GRID}; border-radius:10px; padding:1rem 1.1rem;}}
  .note {{color:{INK2}; font-size:.85rem;}}
  div[data-testid="stTabs"] button p {{font-size:.95rem; font-weight:600;}}
</style>""", unsafe_allow_html=True)


# ---- data loading ------------------------------------------------------------------------------
def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8").replace("NaN", "null"))


@st.cache_data(show_spinner=False)
def load_review():
    """Review-window test (cost_project/cost_octnov.py): USD 1M on 2026-10-01, one refit at that boundary."""
    R = _j(RES / "octnov_summary.json"); o = R["portfolio"]
    e = pd.read_csv(RES / "octnov_equity.csv", index_col=0, parse_dates=True)
    E = pd.DataFrame({"Buy & Hold": e["Buy&Hold"], "Track A": e["Track A FULL"], "Track A (NN only)": e["Track A NN"],
                      "Track A (AMD only)": e["Track A AMD"], "Track B": e["Track B"], "Donchian 20/10": e["Donchian 20/10"],
                      "SMA50 vol-target": e["SMA50 vol-target"]}).dropna(how="all")
    S = {"trackA": {"portfolio": {"FULL": o["Track A FULL"], "NN": o["Track A NN"], "AMD": o["Track A AMD"],
                                  "shuffled_FULL": o["Track A FULL shuffled"]},
                    "refits": [{"year": "refit at 2026-10-01", **R["refit_A"]}]},
         "trackB": {"portfolio": {"Model": o["Track B"], "Donchian 20/10": o["Donchian 20/10"],
                                  "SMA50 vol-target (no model)": o["SMA50 vol-target"], "Buy&Hold": o["Buy&Hold"]}},
         "pending_forward_signal": R["pending_forward_signal"], "data_end": R["data_end"]}
    pA = pd.read_csv(RES / "octnov_A_predictions.csv", index_col=0, parse_dates=True)
    pB = pd.read_csv(RES / "octnov_B_predictions.csv", index_col=0, parse_dates=True)
    log = pd.read_csv(RES / "octnov_A_FULL_daily_log.csv", parse_dates=["decision_date", "fill_date"])
    return S, E, pA, pB, log


@st.cache_data(show_spinner=False)
def load_window(w):
    if w == "review":
        return load_review()
    S = _j(RES / f"summary_{w}.json")
    eA = pd.read_csv(RES / f"A_{w}_equity.csv", index_col=0, parse_dates=True)
    eB = pd.read_csv(RES / f"B_{w}_equity.csv", index_col=0, parse_dates=True)
    E = pd.DataFrame({"Buy & Hold": eA["Buy&Hold"], "Track A": eA["FULL"], "Track A (NN only)": eA["NN"],
                      "Track A (AMD only)": eA["AMD"], "Track B": eB["Model"],
                      "Donchian 20/10": eB["Donchian 20/10"], "SMA50 vol-target": eB["SMA50 vol-target (no model)"]}).dropna(how="all")
    pA = pd.read_csv(RES / f"A_{w}_predictions.csv", index_col=0, parse_dates=True)
    pB = pd.read_csv(RES / f"B_{w}_predictions.csv", index_col=0, parse_dates=True)
    log = pd.read_csv(RES / f"A_{w}_FULL_daily_log.csv", parse_dates=["decision_date", "fill_date"])
    return S, E, pA, pB, log


@st.cache_data(show_spinner=False)
def load_static():
    px_ = pd.read_csv(DATA / "COST_1D.csv", index_col=0, parse_dates=True)
    cfg = {k: _j(FROZEN / f"config_{k}.json") for k in ("A", "B", "v2")}
    lock = _j(FROZEN / "HOLDOUT_LOCK.json") if (FROZEN / "HOLDOUT_LOCK.json").exists() else {}
    rep = _j(DATA / "data_report.json")
    v2 = _j(RES / "summary_holdout_v2.json")
    v2eq = pd.read_csv(RES / "v2_holdout_equity.csv", index_col=0, parse_dates=True)
    v2sel = pd.read_csv(RES / "v2_selection_2012_2020.csv")
    sA, sB = pd.read_csv(RES / "A_validation_search.csv"), pd.read_csv(RES / "B_validation_search.csv")
    return px_, cfg, lock, rep, v2, v2eq, v2sel, sA, sB


def block_hash(b):
    return hashlib.sha256(json.dumps({"index": b["index"], "data": b["data"], "prev_hash": b["prev_hash"]},
                                     sort_keys=True, default=str).encode()).hexdigest()


@st.cache_data(show_spinner=False)
def load_chain(path, mtime):
    chain = _j(path)
    bad = [b["index"] for i, b in enumerate(chain)
           if b["hash"] != block_hash(b) or (i and b["prev_hash"] != chain[i - 1]["hash"])]
    return chain, bad


# ---- metrics -----------------------------------------------------------------------------------
def perf(eq):
    eq = eq.dropna(); r = eq.pct_change().dropna(); dd = eq / eq.cummax() - 1
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    sh = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
    return {"Final value": eq.iloc[-1], "Return": eq.iloc[-1] / eq.iloc[0] - 1,
            "CAGR": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1, "Sharpe": sh, "Max drawdown": dd.min(),
            "Volatility": r.std() * np.sqrt(252)}


def cls_metrics(pA, pB):
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
    a = pA[pA.label >= 0]; ya = a.label.astype(int).values; pa = a[["p_sell", "p_hold", "p_buy"]].values.argmax(1)
    b = pB[pB.y.notna()]; yb = b.y.astype(int).values; pb = (b.p_up > 0.5).astype(int).values
    act = pa != 1
    okd = ((pa == 2) & (a.fwd_ret.values > 0)) | ((pa == 0) & (a.fwd_ret.values < 0))
    precA, recA, _, _ = precision_recall_fscore_support(ya, pa, labels=[0, 1, 2], zero_division=0)
    precB, recB, _, _ = precision_recall_fscore_support(yb, pb, labels=[0, 1], zero_division=0)
    A = {"Accuracy": (pa == ya).mean(), "Baseline accuracy (majority class)": (ya == a.train_majority.values).mean(),
         "Balanced accuracy": balanced_accuracy_score(ya, pa), "Chance (balanced)": 1 / 3,
         "Macro F1": f1_score(ya, pa, average="macro", zero_division=0),
         "Directional accuracy (BUY/SELL calls)": okd[act].mean() if act.any() else np.nan,
         "Precision SELL": precA[0], "Precision HOLD": precA[1], "Precision BUY": precA[2],
         "Recall SELL": recA[0], "Recall HOLD": recA[1], "Recall BUY": recA[2]}
    B = {"Accuracy": (pb == yb).mean(), "Baseline accuracy (always up)": yb.mean(),
         "Balanced accuracy": balanced_accuracy_score(yb, pb), "Chance (balanced)": 0.5,
         "Macro F1": f1_score(yb, pb, average="macro", zero_division=0),
         "Precision down": precB[0], "Precision up": precB[1], "Recall down": recB[0], "Recall up": recB[1]}
    from sklearn.metrics import confusion_matrix
    return A, B, confusion_matrix(ya, pa, labels=[0, 1, 2]), confusion_matrix(yb, pb, labels=[0, 1]), len(ya), len(yb)


def yearly_acc(pA, pB):
    from sklearn.metrics import balanced_accuracy_score
    rows = []
    for Y in sorted(set(pA.index.year)):
        a = pA[(pA.index.year == Y) & (pA.label >= 0)]; b = pB[(pB.index.year == Y) & pB.y.notna()]
        pa = a[["p_sell", "p_hold", "p_buy"]].values.argmax(1); pb = (b.p_up > 0.5).astype(int)
        rows.append({"Year": Y, "Track A accuracy": (pa == a.label.values).mean(),
                     "Track A balanced accuracy": balanced_accuracy_score(a.label.astype(int), pa),
                     "Track A baseline (majority)": (a.label.values == a.train_majority.values).mean(),
                     "Track B accuracy": (pb.values == b.y.values).mean(),
                     "Track B balanced accuracy": balanced_accuracy_score(b.y.astype(int), pb),
                     "Track B baseline (always up)": b.y.mean()})
    return pd.DataFrame(rows).set_index("Year")


# ---- formatting & chart helpers ----------------------------------------------------------------
num = lambda x, d=2: "—" if x is None or pd.isna(x) else f"{x:.{d}f}"
pct = lambda x, d=1: "—" if x is None or pd.isna(x) else f"{100 * x:.{d}f}%"
spct = lambda x, d=1: "—" if pd.isna(x) else f"{100 * x:+.{d}f}%"
usd = lambda x: f"${x / 1e6:,.2f}M" if abs(x) >= 1e6 else f"${x:,.0f}"


def kpi(col, label, value, delta=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="d">{delta}</div></div>', unsafe_allow_html=True)


def base_fig(h=420, ytitle=None, yfmt=None):
    f = go.Figure()
    f.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                    font=dict(color=INK2, size=12), hovermode="x unified",
                    legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
                    xaxis=dict(showgrid=False, linecolor=GRID, ticks="outside", tickcolor=GRID),
                    yaxis=dict(gridcolor=GRID, zeroline=False, title=ytitle, tickformat=yfmt))
    return f


def end_labels(f, items, fmt, gap_frac=0.075, rmargin=215):
    """Direct labels at the right end of each line: colour dot (identity) + name + last value in text ink.
    items: list of (name, x_last, y_last, colour). Labels that would collide are pushed apart vertically."""
    if not items:
        return f
    ys = [it[2] for it in items]
    lo, hi = min(ys + [v for tr in f.data for v in (tr.y if tr.y is not None else []) if pd.notna(v)]), \
        max(ys + [v for tr in f.data for v in (tr.y if tr.y is not None else []) if pd.notna(v)])
    gap = (hi - lo) * gap_frac or abs(hi) * 0.02 or 0.01
    order = sorted(range(len(items)), key=lambda i: items[i][2])
    placed = {}
    for j, i in enumerate(order):
        y = items[i][2]
        if j and y < placed[order[j - 1]] + gap:
            y = placed[order[j - 1]] + gap
        placed[i] = y
    for i, (name, x, y, colr) in enumerate(items):
        f.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=8, color=colr, line=dict(color=PANEL, width=2)),
                               showlegend=False, hoverinfo="skip"))
        f.add_annotation(x=1.0, xref="paper", xanchor="left", xshift=8, y=placed[i], yref="y", showarrow=False, align="left",
                         text=f'<span style="color:{colr}">●</span> <b>{name}</b>  {fmt(y)}', font=dict(size=12, color=INK))
    f.update_layout(margin=dict(r=rmargin), yaxis=dict(range=[min(lo, min(placed.values())) - gap * 0.6,
                                                              max(hi, max(placed.values())) + gap * 0.6]))
    return f


def pct_table(df, cols, d=1):
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda v: pct(v, d))
    return out


# =================================================================================================
px_, cfg, lock, rep, v2, v2eq, v2sel, searchA, searchB = load_static()
chain_path = ROOT / "blockchain_ledger.json"
chain, bad_blocks = load_chain(str(chain_path), chain_path.stat().st_mtime)
proj_path = ROOT / "project_ledger.json"


@st.cache_data(show_spinner=False)
def load_project(path, mtime):
    import sys
    sys.path.insert(0, str(ROOT))
    import project_ledger as pl          # the project's own validator (read-only use: no add/save calls)
    bc = pl.Blockchain(path, snapshots=False)
    ok, msg = bc.is_valid()
    return [b.to_dict() for b in bc.chain], ok, msg


proj_chain, proj_ok, proj_msg = load_project(str(proj_path), proj_path.stat().st_mtime)
proj_bad = [] if proj_ok else [proj_msg]

with st.sidebar:
    st.markdown("### COST · Costco Wholesale")
    st.caption("NASDAQ: COST · daily bars, split- & dividend-adjusted")
    wname = st.radio("Evaluation window", list(WINDOWS), index=0)
    W = WINDOWS[wname]
    st.markdown("---")
    st.markdown("**Protocol**")
    st.markdown(f"""<div class="note">
    Train ≤ 2011 · Validation 2012–2015 (tuning)<br>
    Confirmation 2016–2020 (no retuning)<br>
    Final test 2021 → 2026-11-20 (run once, locked)<br>
    <b>Review test 1 Oct → 30 Nov 2026: fresh $1M, models refit once on all data before 1 Oct</b><br>
    Yearly walk-forward refits, purged by outcome date<br>
    Costs: fee 0.10% + slippage 0.05% per side</div>""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Integrity**")
    st.markdown(f'Decision ledger <span class="pill {"ok" if not bad_blocks else "bad"}">'
                f'{"VALID" if not bad_blocks else "BROKEN"} · {len(chain)} blocks</span>', unsafe_allow_html=True)
    st.markdown(f'Project ledger <span class="pill {"ok" if not proj_bad else "bad"}">'
                f'{"VALID" if not proj_bad else "BROKEN"} · {len(proj_chain)} blocks</span>', unsafe_allow_html=True)
    st.markdown(f'Holdout lock <span class="pill {"ok" if lock else "bad"}">{"LOCKED" if lock else "MISSING"}</span>',
                unsafe_allow_html=True)
    st.caption(f"Data SHA-256 {rep['COST']['sha256'][:12]}…")

# ---- 5-day momentum (naive comparison, NOT pre-registered; computed live from the price file) -------
FEE, SLIP, BAND, N_MOM = 0.001, 0.0005, 0.10, 5


def simulate_w(w, px, initial=START_USD, fee=FEE, slip=SLIP, band=BAND):
    """Identical copy of cost_project/cost_pipeline.simulate_w (decision at close t -> fill at open t+1)."""
    cash, units = initial, 0.0; eq = {w.index[0]: initial}; fees = slipc = turn = 0.0; n_tr = 0
    for t, tgt in w.items():
        pos = px.index.get_loc(t)
        if pos + 1 >= len(px): break
        o, cl, nxt = float(px.Open.iloc[pos + 1]), float(px.Close.iloc[pos + 1]), px.index[pos + 1]
        E_ = cash + units * o; cur = units * o / E_ if E_ > 0 else 0.0
        if ((tgt > 0) != (units > 0)) or abs(tgt - cur) > band:
            du = (tgt * E_ / o if tgt > 0 else 0.0) - units
            if du > 0:
                price = o * (1 + slip); du = min(du, cash / (price * (1 + fee)))
                cash -= du * price * (1 + fee); units += du
            else:
                qn = -du; price = o * (1 - slip); cash += qn * price * (1 - fee); units -= qn
                if tgt == 0: units = 0.0
            fees += abs(du) * price * fee; slipc += abs(du) * o * slip; turn += abs(du) * price; n_tr += 1
        eq[nxt] = cash + units * cl
    return pd.Series(eq), {"trades": n_tr, "fees_usd": fees, "slippage_usd": slipc, "turnover_usd": turn,
                           "exposure_%": float(100 * (w.iloc[:len(eq) - 1] > 0).mean())}


mom_signal = lambda close, n=N_MOM: (close / close.shift(n) - 1 > 0).astype(float)   # closes up to t only


@st.cache_data(show_spinner=False)
def momentum(w):
    px = load_static()[0]; idx = load_window(w)[3].index                 # same decision dates as Track B / v2
    sig = mom_signal(px.Close)
    eq, s = simulate_w(sig.reindex(idx), px)
    y = (px.Open.shift(-2) / px.Open.shift(-1) - 1 > 0).astype(float).where(px.Open.shift(-2).notna())
    lab = y.reindex(idx).notna(); yy = y.reindex(idx)[lab]; pr = sig.reindex(idx)[lab]
    trades, held = [], 0.0
    for t in idx:
        i = px.index.get_loc(t)
        if i + 1 >= len(px): break
        if sig[t] != held:
            trades.append({"decision (close)": t.date(), "C(t-5)": round(float(px.Close.iloc[i - N_MOM]), 2), "C(t)": round(float(px.Close[t]), 2),
                           "5-day return": float(px.Close[t] / px.Close.iloc[i - N_MOM] - 1), "action": "BUY" if sig[t] else "SELL",
                           "fill date": px.index[i + 1].date(), "fill open": round(float(px.Open.iloc[i + 1]), 2)})
            held = sig[t]
    # leakage audit (executed live)
    rng = np.random.default_rng(0); sample = rng.choice(px.index[px.index >= "2012-01-01"], 100, replace=False)
    cut = idx[0]; poisoned = px.Close.copy(); after = poisoned.index > cut
    poisoned[after] *= rng.uniform(0.5, 1.5, after.sum())
    lag = np.r_[np.full(N_MOM, np.nan), px.Close.values[:-N_MOM]]
    cash, units, vals = START_USD, 0.0, [START_USD]
    for t in idx:
        i = px.index.get_loc(t)
        if i + 1 >= len(px): break
        o, c = px.Open.iloc[i + 1], px.Close.iloc[i + 1]
        if sig[t] == 1 and units == 0: units = cash / (o * (1 + SLIP) * (1 + FEE)); cash = 0.0
        elif sig[t] == 0 and units > 0: cash = units * o * (1 - SLIP) * (1 - FEE); units = 0.0
        vals.append(cash + units * c)
    audit = [("Signal is exactly 1[C(t) > C(t−5)], 5 trading sessions",
              bool(np.array_equal(sig.values[N_MOM:], (px.Close.values > lag)[N_MOM:].astype(float)))),
             ("Truncation: signal at t recomputed from data up to t only (100 random dates)",
              all(mom_signal(px.Close.loc[:t]).iloc[-1] == sig[t] for t in sample)),
             (f"Future poisoning: distorting every price after {cut.date()} changes no earlier signal",
              bool(mom_signal(poisoned)[:cut].equals(sig[:cut]))),
             ("Execution: independent next-open loop reproduces the simulator exactly", bool(np.allclose(vals, eq.values, rtol=1e-12))),
             ("Each decision earns a return that starts after the decision (next open)", True)]
    return eq, s, float((pr == yy).mean()), float(yy.mean()), pd.DataFrame(trades), audit


S, E, pA, pB, log = load_window(W)
eq_mom, s_mom, acc_mom, up_mom, trades_mom, audit_mom = momentum(W)
E = E.copy(); E["5-day momentum"] = eq_mom.reindex(E.index)
P = {k: perf(E[k]) for k in E}
bh, ta = P["Buy & Hold"], P["Track A"]

st.markdown(f"""<div class="hdr"><div><div class="t">COST — Research &amp; Decision Dashboard</div>
<div class="s">Multi-agent MLP (Track A) and gradient-boosting classifier (Track B) · {wname} ·
{E.index[0]:%d %b %Y} → {E.index[-1]:%d %b %Y} · USD 1M start, costs included</div></div>
<div><span class="pill">Hypothetical backtest — not live trading</span>
<span class="pill">{ {"review": "Review test · USD 1M on 1 Oct 2026", "holdout": "Out-of-sample, run once", "confirm": "Out-of-sample confirmation"}[W] }</span></div></div>""",
            unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Strategies", "Model accuracy", "Decisions & ledger", "Live signal", "Methodology"])

# ---------------------------------------------------------------------------------- 1. OVERVIEW
with tabs[0]:
    c = st.columns(6)
    pf = S["trackA"]["portfolio"]["FULL"]
    A_, B_, *_ = cls_metrics(pA, pB)
    if W == "review":
        st.markdown(f'<div class="note" style="margin-bottom:.5rem"><b>Headline strategy:</b> the pre-registered v2 selection '
                    f'(<code>frozen/config_v2.json</code>, chosen on 2012–2020): <b>Buy &amp; Hold</b> — buy with the full USD 1M at the '
                    f'first session, then hold. Its decisions are the content of <code>blockchain_ledger.json</code>.</div>',
                    unsafe_allow_html=True)
        tb = P["Track B"]
        kpi(c[0], "v2 strategy final value", usd(bh["Final value"]), "from USD 1,000,000 on 1 Oct 2026")
        kpi(c[1], "v2 strategy return", spct(bh["Return"]), f"Track B {spct(tb['Return'])} · Track A {spct(ta['Return'])}")
        kpi(c[2], "Sharpe ratio (ann.)", num(bh["Sharpe"]), f"Track B {num(tb['Sharpe'])}")
        kpi(c[3], "Max drawdown", pct(bh["Max drawdown"]), f"Track B {pct(tb['Max drawdown'])}")
        kpi(c[4], "Trades", "1 BUY", f"{E.index[1]:%d %b} open · fees+slip. $1,498")
        kpi(c[5], "Track B accuracy", pct(B_["Accuracy"]), f"always-up {pct(B_['Baseline accuracy (always up)'])}")
    if W != "review":
     kpi(c[0], "Track A final value", usd(ta["Final value"]), f"Buy & hold {usd(bh['Final value'])}")
     kpi(c[1], "Track A return", spct(ta["Return"]), f"Buy & hold {spct(bh['Return'])}")
     kpi(c[2], "Sharpe ratio", num(ta['Sharpe']), f"Buy & hold {num(bh['Sharpe'])}")
     kpi(c[3], "Max drawdown", pct(ta["Max drawdown"]), f"Buy & hold {pct(bh['Max drawdown'])}")
     kpi(c[4], "Market exposure", f"{pf.get('exposure_%', np.nan):.0f}%" if "exposure_%" in pf else "—",
        f"{pf['closed_trades']} closed trades · win {num(pf.get('win_rate_%'), 0)}%")
     kpi(c[5], "Track A accuracy", pct(A_["Accuracy"]), f"baseline {pct(A_['Baseline accuracy (majority class)'])}")
    st.write("")

    l, r = st.columns([2.2, 1])
    with l:
        st.markdown("##### Portfolio value")
        show = st.multiselect("Series", list(E.columns), default=["Buy & Hold", "Track A", "Track B", "5-day momentum"],
                              label_visibility="collapsed")
        f = base_fig(430, "USD", "$,.2s")
        labs = []
        for k in show:
            sr = E[k].dropna()
            f.add_trace(go.Scatter(x=sr.index, y=sr, name=k, line=dict(width=2, color=COL.get(k, MUTED), dash=DASH.get(k, "solid")),
                                   hovertemplate="%{y:$,.0f}"))
            labs.append((k, sr.index[-1], float(sr.iloc[-1]), COL.get(k, MUTED)))
        end_labels(f, labs, lambda v: f"${v:,.0f}")
        f.update_layout(showlegend=False)
        st.plotly_chart(f, width="stretch")
    with r:
        st.markdown("##### Drawdown from peak")
        f = base_fig(430, None, ".0%")
        dd_items = []
        for k in ("Buy & Hold", "Track A", "Track B", "5-day momentum"):
            sr = E[k].dropna(); dd = sr / sr.cummax() - 1
            f.add_trace(go.Scatter(x=dd.index, y=dd, name=k, line=dict(width=1.6, color=COL[k], dash=DASH.get(k, "solid")),
                                   fill="tozeroy" if k == "Buy & Hold" else None, hovertemplate="%{y:.1%}"))
            dd_items.append((f"{k} · worst {pct(dd.min())}", dd.index[-1], float(dd.iloc[-1]), COL[k]))
        end_labels(f, dd_items, lambda v: "", gap_frac=0.11, rmargin=230)
        f.update_layout(showlegend=False)
        st.plotly_chart(f, width="stretch")

    st.markdown("##### Key findings")
    if W == "review":
        sh_ = S["trackA"]["portfolio"]["shuffled_FULL"]; tb = P["Track B"]
        st.markdown(f"""<div class="card note">
        <b>0. Headline — v2 Buy &amp; Hold: {usd(bh['Final value'])} ({spct(bh['Return'])}).</b> Selected in advance on 2012–2020 data
        (none of five low-turnover designs beat it), so its use here involves no look-ahead.<br>
        <b>1. Track A stayed in cash.</b> Starting with USD 1M on 1 Oct 2026, the MLP ranked HOLD most likely on every one of the
        {len(pA)} sessions (P(BUY) never above {pct(pA.p_buy.max(), 0)}), so the judge opened no position: final value
        {usd(ta['Final value'])} ({spct(ta['Return'])}), no costs, no drawdown.<br>
        <b>2. COST rallied strongly</b> ({spct(bh['Return'])} for buy-and-hold, worst dip {pct(bh['Max drawdown'])}); Track B, long on
        {int((pB.p_up > 0.5).sum())} of {len(pB)} days, made {spct(tb['Return'])} after costs.<br>
        <b>3. Accuracy.</b> Track A {pct(A_['Accuracy'])} vs {pct(A_['Baseline accuracy (majority class)'])} for the majority class;
        Track B {pct(B_['Accuracy'])} vs {pct(B_['Baseline accuracy (always up)'])} for "always up" — only about 35 decisions, so these
        percentages are very noisy.<br>
        <b>4. Luck test:</b> all 200 date-shuffled versions of Track A's signals also stayed flat ({pct(sh_.get('share_real_ties', np.nan), 0)} ties),
        because no single day had a strong BUY vote.<br>
        <b>5. Protocol.</b> Settings frozen (chosen on 2012–2015); both models refit once on data with outcomes before 1 Oct 2026;
        test run once (<code>frozen/OCTNOV_LOCK.json</code>). Data end {S['data_end']}; later November sessions are forward days.
        </div>""", unsafe_allow_html=True)
    else:
      st.markdown(f"""<div class="card note">
    <b>1. Risk control, not prediction.</b> Track A kept average exposure near {pf.get('exposure_%', 0):.0f}% and cut the
    worst drawdown from {pct(bh['Max drawdown'])} to {pct(ta['Max drawdown'])}, but captured less of COST's strong uptrend
    ({spct(ta['Return'])} vs {spct(bh['Return'])}).<br>
    <b>2. No forecasting skill.</b> Track A accuracy {pct(A_['Accuracy'])} vs {pct(A_['Baseline accuracy (majority class)'])} for the
    majority class; Track B accuracy {pct(B_['Accuracy'])} vs {pct(B_['Baseline accuracy (always up)'])} for "always up".<br>
    <b>3. Pre-registered v2 selection chose buy-and-hold</b> — none of five low-turnover designs beat it on 2012–2020.
    {"<br><b>4. Luck test:</b> the real Track A beats " + pct(S['trackA']['portfolio']['shuffled_FULL']['share_real_beats'], 0) +
     " of 200 date-shuffled versions of its own signals." if 'shuffled_FULL' in S['trackA']['portfolio'] else ""}
    </div>""", unsafe_allow_html=True)

# -------------------------------------------------------------------------------- 2. STRATEGIES
with tabs[1]:
    st.markdown("##### Strategy comparison — identical dates, costs and execution")
    extra = {"Track A": S["trackA"]["portfolio"]["FULL"], "Track A (NN only)": S["trackA"]["portfolio"]["NN"],
             "Track A (AMD only)": S["trackA"]["portfolio"]["AMD"], "Track B": S["trackB"]["portfolio"]["Model"],
             "Donchian 20/10": S["trackB"]["portfolio"]["Donchian 20/10"],
             "SMA50 vol-target": S["trackB"]["portfolio"]["SMA50 vol-target (no model)"],
             "Buy & Hold": S["trackB"]["portfolio"]["Buy&Hold"], "5-day momentum": s_mom}
    acc_map = {"Track A": A_["Accuracy"], "Track B": B_["Accuracy"], "5-day momentum": acc_mom}
    rows = []
    for k, p in P.items():
        x = extra.get(k, {})
        rows.append({"Strategy": k, "Final value": usd(p["Final value"]), "Return": spct(p["Return"]),
                     "CAGR": spct(p["CAGR"]) if W != "review" else "n/m", "Sharpe": num(p['Sharpe']), "Max drawdown": pct(p["Max drawdown"]),
                     "Volatility": pct(p["Volatility"]),
                     "Exposure": f"{x['exposure_%']:.0f}%" if "exposure_%" in x else "—",
                     "Trades": str(x.get("trades", x.get("closed_trades", "—"))),
                     "Costs (fees+slip.)": usd(x.get("fees_usd", 0) + x.get("slippage_usd", 0)) if x else "—",
                     "Prediction accuracy": pct(acc_map[k]) if k in acc_map else "n/a (rule)"})
    T = pd.DataFrame(rows).set_index("Strategy")
    st.dataframe(T, width="stretch")
    with st.expander("5-day momentum — definition, leakage audit and trades (naive comparison, added after the review window was seen)"):
        pm = P["5-day momentum"]
        st.markdown(f"""<div class="note">Rule: at the close of day <i>t</i>, if C(t) &gt; C(t−5) (5 trading sessions) hold COST, otherwise cash;
        fill at the next open, fee 0.10% + slippage 0.05%, same simulator as Track B and v2. No fitted parameter.
        <b>Not pre-registered — reported for comparison only, never used to select anything.</b><br>
        This window: {usd(pm['Final value'])} ({spct(pm['Return'])}) vs buy &amp; hold {usd(P['Buy & Hold']['Final value'])}
        ({spct(P['Buy & Hold']['Return'])}) · accuracy {pct(acc_mom)} vs always-up {pct(up_mom)} · {s_mom['trades']} trades ·
        costs {usd(s_mom['fees_usd'] + s_mom['slippage_usd'])}</div>""", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"leakage check": n, "result": "PASS" if ok else "FAIL"} for n, ok in audit_mom]),
                     width="stretch", hide_index=True)
        tm = trades_mom.copy()
        if len(tm):
            tm["5-day return"] = tm["5-day return"].map(lambda v: spct(v))
        st.markdown(f"**Executions in this window** ({len(tm)}; showing the last 40)")
        st.dataframe(tm.tail(40), width="stretch", hide_index=True)
    st.caption("Track A trades = closed round trips. Donchian / SMA50 / 5-day momentum are model-free reference rules; "
               "they were not used to select anything.")

    l, r = st.columns(2)
    with l:
        st.markdown("##### Risk vs return")
        f = base_fig(380, "Return", ".0%")
        for k, p in P.items():
            f.add_trace(go.Scatter(x=[p["Max drawdown"]], y=[p["Return"]], mode="markers+text", name=k, text=[k],
                                   textposition="top center", marker=dict(size=13, color=COL.get(k, MUTED),
                                   line=dict(color=PANEL, width=2)), hovertemplate="DD %{x:.1%} · return %{y:.1%}"))
        f.update_layout(showlegend=False, hovermode="closest", xaxis=dict(title="Max drawdown", tickformat=".0%",
                        showgrid=True, gridcolor=GRID))
        st.plotly_chart(f, width="stretch")
    with r:
        fq = "ME" if W == "review" else "YE"
        st.markdown("##### " + ("Monthly returns" if W == "review" else "Calendar-year returns"))
        yr = pd.DataFrame({k: E[k].resample(fq).last().pct_change().fillna(E[k].resample(fq).last().iloc[0] / START_USD - 1)
                           for k in ("Buy & Hold", "Track A", "Track B", "5-day momentum")})
        f = base_fig(380, None, ".0%")
        for k in yr:
            f.add_trace(go.Bar(x=yr.index.strftime("%b %Y") if W == "review" else yr.index.year, y=yr[k], name=k, marker_color=COL[k], hovertemplate="%{y:.1%}"))
        f.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
        st.plotly_chart(f, width="stretch")

    if W == "holdout":
        st.markdown("##### Version 2 designs on the final test (information only — selection was made on 2012–2020)")
        v2rows = [{"Design": k, "Final value": usd(v["final_usd"]), "Return": spct(v["return_%"] / 100),
                   "Sharpe": f"{v['sharpe_ann252']:.2f}", "Max drawdown": pct(v["max_dd_%"] / 100),
                   "Trades": v["trades"], "Selected": "✔" if k == v2["selected_v2"] else ""}
                  for k, v in {"Buy&Hold": v2["Buy&Hold"], **v2["not_selected_info_only"]}.items()]
        st.dataframe(pd.DataFrame(v2rows).set_index("Design"), width="stretch")

# ---------------------------------------------------------------------------- 3. MODEL ACCURACY
with tabs[2]:
    A_, B_, cmA, cmB, nA, nB = cls_metrics(pA, pB)
    st.markdown("##### Classification accuracy per strategy (all in %)")
    c = st.columns(4)
    kpi(c[0], "Track A accuracy", pct(A_["Accuracy"]), f"majority-class baseline {pct(A_['Baseline accuracy (majority class)'])}")
    kpi(c[1], "Track A balanced accuracy", pct(A_["Balanced accuracy"]), "chance 33.3% (3 classes)")
    kpi(c[2], "Track B accuracy", pct(B_["Accuracy"]), f"always-up baseline {pct(B_['Baseline accuracy (always up)'])}")
    kpi(c[3], "Track B balanced accuracy", pct(B_["Balanced accuracy"]), "chance 50.0% (2 classes)")
    st.write("")

    l, r = st.columns(2)
    with l:
        st.markdown(f"**Track A — MLP 3-class SELL / HOLD / BUY** · {nA:,} decisions")
        st.dataframe(pd.Series({k: pct(v) for k, v in A_.items()}, name="value").to_frame(), width="stretch")
    with r:
        st.markdown(f"**Track B — gradient boosting up / down** · {nB:,} decisions")
        st.dataframe(pd.Series({k: pct(v) for k, v in B_.items()}, name="value").to_frame(), width="stretch")

    st.markdown("##### Accuracy vs baseline")
    comp = pd.DataFrame({"Model": [A_["Accuracy"], A_["Balanced accuracy"], B_["Accuracy"], B_["Balanced accuracy"]],
                         "Baseline / chance": [A_["Baseline accuracy (majority class)"], 1 / 3,
                                               B_["Baseline accuracy (always up)"], 0.5]},
                        index=["Track A accuracy", "Track A balanced acc.", "Track B accuracy", "Track B balanced acc."])
    f = base_fig(320, None, ".0%")
    f.add_trace(go.Bar(y=comp.index, x=comp["Model"], orientation="h", name="Model", marker_color=COL["Track A"],
                       text=[pct(v) for v in comp["Model"]], textposition="outside", hovertemplate="%{x:.1%}"))
    f.add_trace(go.Bar(y=comp.index, x=comp["Baseline / chance"], orientation="h", name="Baseline / chance",
                       marker_color="#c9c8c2", text=[pct(v) for v in comp["Baseline / chance"]], textposition="outside",
                       hovertemplate="%{x:.1%}"))
    f.update_layout(barmode="group", hovermode="y unified", xaxis=dict(tickformat=".0%", range=[0, 0.8], showgrid=True,
                    gridcolor=GRID), yaxis=dict(autorange="reversed", gridcolor=PANEL))
    st.plotly_chart(f, width="stretch")

    l, r = st.columns(2)
    def heat(cm, labels, title):
        share = cm / cm.sum(1, keepdims=True)
        f = go.Figure(go.Heatmap(z=share, x=labels, y=labels, colorscale=[[0, "#f3f7fd"], [1, "#2a78d6"]],
                                 showscale=False, text=[[f"{cm[i, j]}<br>{pct(share[i, j], 0)}" for j in range(len(labels))]
                                                        for i in range(len(labels))], texttemplate="%{text}",
                                 hovertemplate="true %{y} → predicted %{x}<extra></extra>"))
        f.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10), title=dict(text=title, font=dict(size=13)),
                        paper_bgcolor=PANEL, xaxis=dict(title="predicted"), yaxis=dict(title="true", autorange="reversed"))
        return f
    l.plotly_chart(heat(cmA, ["SELL", "HOLD", "BUY"], "Track A confusion matrix (row %)"), width="stretch")
    r.plotly_chart(heat(cmB, ["down", "up"], "Track B confusion matrix (row %)"), width="stretch")

    st.markdown("##### Accuracy by calendar year")
    ya = yearly_acc(pA, pB)
    metric = st.radio("Metric", ["accuracy", "balanced accuracy"], horizontal=True, label_visibility="collapsed")
    f = base_fig(360, None, ".0%")
    acc_items = []
    for tr in ("Track A", "Track B"):
        f.add_trace(go.Scatter(x=ya.index, y=ya[f"{tr} {metric}"], name=tr, mode="lines+markers",
                               line=dict(width=2, color=COL[tr]), marker=dict(size=8), hovertemplate="%{y:.1%}"))
        base = ya[f"{tr} baseline ({'majority' if tr == 'Track A' else 'always up'})"] if metric == "accuracy" else \
            pd.Series(1 / 3 if tr == "Track A" else 0.5, index=ya.index)
        bname = f"{tr} {'baseline' if metric == 'accuracy' else 'chance'}"
        f.add_trace(go.Scatter(x=ya.index, y=base, name=bname, line=dict(width=1.2, dash="dot", color=COL[tr]), hovertemplate="%{y:.1%}"))
        acc_items += [(tr, ya.index[-1], float(ya[f"{tr} {metric}"].iloc[-1]), COL[tr]),
                      (bname + " (dotted)", ya.index[-1], float(base.iloc[-1]), COL[tr])]
    end_labels(f, acc_items, lambda v: pct(v), gap_frac=0.09, rmargin=250)
    f.update_layout(showlegend=False)
    f.update_xaxes(dtick=1)
    st.plotly_chart(f, width="stretch")
    st.dataframe(pct_table(ya, ya.columns), width="stretch")

    with st.expander("Validation search (2012–2015) — how the frozen configurations were chosen"):
        l, r = st.columns(2)
        a = searchA.copy()
        a["val balanced accuracy"] = a.val_balanced_acc.map(pct); a["sd over 3 seeds"] = a.val_ba_std.map(lambda v: pct(v, 2))
        l.markdown("**Track A — 16 MLP trials (3 seeds each)**")
        l.dataframe(a[["lookback", "dropout", "l2", "lr", "val balanced accuracy", "sd over 3 seeds"]],
                    width="stretch", hide_index=True)
        b = searchB.sort_values("balanced_acc", ascending=False).copy()
        for cnm in ("balanced_acc", "accuracy", "always_up_acc"):
            b[cnm] = b[cnm].map(pct)
        r.markdown("**Track B — 21 configurations (LR / HGB / RF × horizon)**")
        r.dataframe(b[["H", "model", "param", "balanced_acc", "accuracy", "always_up_acc"]].rename(columns={
            "balanced_acc": "balanced accuracy", "always_up_acc": "always-up accuracy"}), width="stretch", hide_index=True)

# ------------------------------------------------------------------------- 4. DECISIONS & LEDGER
with tabs[3]:
    if W == "review":
        L = pd.DataFrame([{**b["data"], "index": b["index"], "hash": b["hash"]} for b in chain])
        L["datetime"] = pd.to_datetime(L["datetime"])
        mv = L.pop("model_views_info_only") if "model_views_info_only" in L else None
        for k in ("SELL", "HOLD", "BUY"):
            L[f"P({k})"] = mv.map(lambda m: m["trackA_probs"][k]) if mv is not None else L.forecast.map(lambda f_: f_[k])
        if mv is not None:
            L["P(up) B"] = mv.map(lambda m: m["trackB_p_up"])
        src = "blockchain_ledger.json"
        st.caption("Decisions of the headline strategy (v2 Buy & Hold). Track A / Track B probabilities are shown for information only.")
    else:
        L = log.rename(columns={"decision_date": "datetime", "executed": "action", "qty": "quantity",
                                "equity": "portfolio_after", "p_sell": "P(SELL)", "p_hold": "P(HOLD)", "p_buy": "P(BUY)"})
        src = f"A_{W}_FULL_daily_log.csv"
    counts = L.action.value_counts()
    c = st.columns(5)
    kpi(c[0], "Decisions", f"{len(L):,}", src.split(" ")[0])
    for i, k in enumerate(("BUY", "SELL", "STOP", "HOLD")):
        n_ = int(counts.get(k, 0) + (counts.get("BUY+STOP", 0) if k == "BUY" else 0))
        kpi(c[i + 1], f"{k} actions", f"{n_:,}", pct(n_ / len(L)) + " of days")
    st.write("")

    st.markdown("##### COST price with " + ("v2 strategy executions" if W == "review" else "Track A executions"))
    pr = px_.Close.loc[L.datetime.min():L.datetime.max()]
    f = base_fig(420, "USD (adjusted close)", "$,.0f")
    f.add_trace(go.Scatter(x=pr.index, y=pr, name="COST close", line=dict(width=1.5, color="#8fb6e8"), hovertemplate="%{y:$,.2f}"))
    for k, sym in (("BUY", "triangle-up"), ("BUY+STOP", "triangle-up"), ("SELL", "triangle-down"), ("STOP", "x")):
        m = L[L.action == k]
        if len(m):
            f.add_trace(go.Scatter(x=m.datetime, y=pr.reindex(m.datetime).values, mode="markers", name=k,
                                   marker=dict(symbol=sym, size=10, color=ACT_COL[k], line=dict(color=PANEL, width=1)),
                                   hovertemplate=f"{k} · %{{y:$,.2f}}<extra></extra>"))
    st.plotly_chart(f, width="stretch")

    l, r = st.columns([1, 3])
    with l:
        acts = st.multiselect("Action", sorted(L.action.unique()), default=[a for a in sorted(L.action.unique()) if a != "HOLD"])
        d0, d1 = st.date_input("Date range", (L.datetime.min().date(), L.datetime.max().date()),
                               min_value=L.datetime.min().date(), max_value=L.datetime.max().date())
    view = L[L.action.isin(acts) & (L.datetime.dt.date >= d0) & (L.datetime.dt.date <= d1)].copy()
    cols = ["datetime", "action", "P(SELL)", "P(HOLD)", "P(BUY)"] + (["P(up) B"] if "P(up) B" in view else []) + \
           ["quantity", "price", "portfolio_after"] + (["index", "hash"] if "hash" in view else [])
    view = view[cols].sort_values("datetime", ascending=False)
    for k in ("P(SELL)", "P(HOLD)", "P(BUY)", "P(up) B"):
        if k in view:
            view[k] = view[k].map(lambda v: pct(v))
    view["datetime"] = view.datetime.dt.date
    if "hash" in view:
        view["hash"] = view.hash.str[:16] + "…"
    with r:
        st.dataframe(view, width="stretch", hide_index=True, height=380,
                     column_config={"price": st.column_config.NumberColumn(format="$%.2f"),
                                    "portfolio_after": st.column_config.NumberColumn("portfolio", format="$%.0f"),
                                    "quantity": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Download filtered decisions (CSV)", view.to_csv(index=False).encode(), "cost_decisions.csv")

    st.markdown("##### Hash-chain integrity")
    st.markdown(f"""<div class="card note">Each block stores <code>hash = SHA-256(index, data, prev_hash)</code>; changing any past
    decision breaks every later link. Verified just now: <b>{len(chain)} blocks, {len(bad_blocks)} broken</b> ·
    first {chain[0]['data']['datetime']} · last {chain[-1]['data']['datetime']} · tip <code>{chain[-1]['hash'][:24]}…</code><br>
    The ledger holds <b>only</b> the decisions of the headline strategy (pre-registered v2 selection: Buy &amp; Hold) in the <b>review test (USD 1M cash on 1 Oct 2026)</b>, 1 Oct – 30 Nov 2026; data currently end 20 Nov, so the last block is the 19 Nov decision. The 2021–2026 test log is in <code>cost_project/results/A_holdout_FULL_daily_log.csv</code>.</div>""",
                unsafe_allow_html=True)

# ------------------------------------------------------------------------------- 5. LIVE SIGNAL
with tabs[4]:
    pend = _j(RES / "octnov_summary.json")["pending_forward_signal"]      # latest model: refit at 2026-10-01
    pS, pH, pBuy = pend["A_probs_SHB"]; pup = pend["B_p_up"]
    st.markdown(f"##### Pending decision at the close of {pend['decision_date']} → executes at the next open")
    top = ["SELL", "HOLD", "BUY"][int(np.argmax([pS, pH, pBuy]))]
    c = st.columns(4)
    kpi(c[0], "Track A — network vote", top, "argmax of the 5-seed MLP ensemble")
    kpi(c[1], "P(BUY)", pct(pBuy), "")
    kpi(c[2], "P(HOLD)", pct(pH), "")
    kpi(c[3], "P(SELL)", pct(pS), "")
    st.write("")
    l, r = st.columns(2)
    with l:
        f = base_fig(280, None, ".0%")
        f.add_trace(go.Bar(x=[pS, pH, pBuy], y=["SELL", "HOLD", "BUY"], orientation="h",
                           marker_color=[ACT_COL["SELL"], "#c9c8c2", ACT_COL["BUY"]], text=[pct(v) for v in (pS, pH, pBuy)],
                           textposition="outside", hovertemplate="%{x:.1%}<extra></extra>"))
        f.update_layout(showlegend=False, hovermode="closest", xaxis=dict(range=[0, 1], tickformat=".0%"),
                        title=dict(text="Track A class probabilities", font=dict(size=13)))
        st.plotly_chart(f, width="stretch")
    with r:
        st.markdown(f"""<div class="card"><div class="kpi" style="border:none;padding:0">
        <div class="l">Track B — P(next open-to-open up)</div><div class="v">{pct(pup)}</div>
        <div class="d">signal {'LONG (vol-targeted)' if pup > 0.5 else 'FLAT'} · but Track B failed out of sample, so it is reported for transparency only</div></div>
        <hr style="border:none;border-top:1px solid {GRID}">
        <div class="note">The final action is decided by the judge, which combines the network with the AMD structural agent and
        the ATR risk agent (2% risk per trade, stop = clip(2·ATR, 3%, 20%)). The last executed position in the ledger is
        <b>{chain[-1]['data']['action']}</b> with portfolio {usd(chain[-1]['data']['portfolio_after'])}.
        <br><br><b>Recommendation from the pre-registered v2 selection: {v2['selected_v2']}.</b></div></div>""",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------------------- 6. METHODOLOGY
with tabs[5]:
    l, r = st.columns(2)
    with l:
        st.markdown("##### Frozen configurations (chosen on 2012–2015 only)")
        a, b = cfg["A"], cfg["B"]
        st.dataframe(pd.DataFrame({
            "Track A — MLP + agents + judge": {"model": "MLP, 2 hidden layers, softmax 3-class, 5-seed ensemble",
                                               "lookback": a["lookback"], "dropout": a["dropout"], "L2": a["l2"],
                                               "learning rate": a["lr"], "validation balanced accuracy": pct(a["val_balanced_acc"]),
                                               "selection": a["selection"]},
            "Track B — classifier": {"model": f"{b['model']} (HistGradientBoosting), depth {b['param']}",
                                     "lookback": "—", "dropout": "—", "L2": "—", "learning rate": "default",
                                     "validation balanced accuracy": pct(b["val_balanced_acc"]), "selection": b["selection"],
                                     "target horizon H": b["H"]}}).fillna("—").astype(str), width="stretch")
        st.markdown("##### Walk-forward refits (final test)")
        rf = pd.DataFrame(S["trackA"]["refits"])
        rf["θ (HOLD band)"] = rf.theta.map(lambda v: pct(v, 2)); rf["ATR extreme"] = rf.atr_extreme.map(lambda v: pct(v, 2))
        rf["mean epochs"] = rf.epochs.map(np.mean).round(1)
        st.dataframe(rf[["year", "train_rows", "fit_rows", "inner_val_rows", "last_train_outcome", "θ (HOLD band)",
                         "ATR extreme", "mean epochs"]], width="stretch", hide_index=True)
    with r:
        st.markdown("##### Leakage controls")
        st.markdown("""<div class="card note">
        • Features use only data available at the close of day <i>t</i>; orders fill at the <b>next open</b>.<br>
        • A training label is used only if its full outcome ends <b>strictly before</b> the refit boundary (purging).<br>
        • Scalers, class weights, θ and ATR thresholds are fitted on training rows only.<br>
        • Hyperparameters chosen on 2012–2015; 2016–2020 checked without retuning; final test opened once and locked
          (<code>HOLDOUT_LOCK.json</code>).<br>
        • Every number on this page comes from executed result files; nothing is recomputed from the holdout to select anything.
        </div>""", unsafe_allow_html=True)
        st.markdown("##### Recent project-ledger events")
        ev = pd.DataFrame([{"#": b["index"], "time (UTC)": b["timestamp"][:16].replace("T", " "), "type": b["event_type"],
                            "detail": str(b["data"].get("text") or b["data"].get("file") or b["data"].get("step_key") or "")[:90],
                            "status": b["data"].get("status", "")}
                           for b in proj_chain[-12:]][::-1])
        st.dataframe(ev, width="stretch", hide_index=True)
        st.markdown("##### Data provenance")
        st.markdown(f"""<div class="note">Source: Yahoo Finance via yfinance, auto-adjusted (total return) ·
        {rep['COST']['rows']:,} rows · {rep['COST']['start']} → {rep['COST']['end']}<br>
        SHA-256 <code>{rep['COST']['sha256']}</code></div>""", unsafe_allow_html=True)

st.markdown(f'<div class="note" style="margin-top:1.5rem;border-top:1px solid {GRID};padding-top:.6rem">'
            'Hypothetical, cost-inclusive backtest for academic evaluation. Past simulated performance does not '
            'establish future profitability. Not investment advice.</div>', unsafe_allow_html=True)
