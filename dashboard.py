"""COST (Costco Wholesale) research & decision dashboard — v2 (interactive).

    cd "C:\\Users\\hp\\S7\\Prediction BOT"
    C:\\Users\\hp\\anaconda3\\python.exe -m streamlit run dashboard.py

READ-ONLY: it reads the frozen configs, the executed result files in cost_project/results/,
blockchain_ledger.json and project_ledger.json. It never trains, re-tunes or writes anything.
Live computations are limited to model-free rules (5-day momentum, Donchian, SMA50 position paths),
metrics on the stored equity curves, and the hash-chain check.
All figures are hypothetical backtests (executed offline), not live trading.
Previous versions: AUDIT_BACKUP_20261121/dashboard_COST_v1_20261123.py, dashboard_QNT_original.py.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
CP = ROOT / "cost_project"
RES, FROZEN, DATA = CP / "results", CP / "frozen", CP / "data"
START_USD = 1_000_000
sys.path.insert(0, str(CP))
import qnt_core as q  # noqa: E402  (feature lists + agent constants only; no training here)

# ---- design tokens (validated palette, same as the notebook) -----------------------------------
SURFACE, PANEL, INK, INK2, MUTED, GRID = "#f7f7f5", "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
ACCENT = "#2a78d6"
COL = {"Buy & Hold": "#2a78d6", "Track A": "#eb6834", "Track B": "#1baf7a",
       "Donchian 20/10": "#eda100", "SMA50 vol-target": "#e87ba4", "5-day momentum": "#008300",
       "Track A (NN only)": "#b8b7b1", "Track A (AMD only)": "#8a8984", "Track C": "#7a52c7"}
DASH = {"5-day momentum": "dash", "Track A (NN only)": "dot", "Track A (AMD only)": "dot"}
ACT_COL = {"BUY": "#1baf7a", "SELL": "#eb6834", "STOP": "#c0392b", "BUY+STOP": "#eda100", "HOLD": "#b8b7b1"}
CLS_COL = {"SELL": "#eb6834", "HOLD": "#c9c8c2", "BUY": "#1baf7a"}
WINDOWS = {"Review test · Oct–Nov 2026 ($1M)": "review", "Final test · 2021 → 2026": "holdout",
           "Confirmation · 2016 → 2020": "confirm"}
MAIN = ["Track C", "Buy & Hold", "Track A", "Track B", "5-day momentum", "Donchian 20/10", "SMA50 vol-target"]
C_WIN = {"review": "octnov", "holdout": "holdout", "confirm": "confirm"}   # Track C result files per window
MAIN_KEY = "Track C · LSTM + 4 agents"     # main strategy (decision ledger) since 2026-12-01; post-hoc choice, see AUDIT_NOTES §7
FEE, SLIP, BAND, N_MOM, VOL_TARGET = 0.001, 0.0005, 0.10, 5, 0.40

st.set_page_config(page_title="COST · Research & Decision Dashboard", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(f"""
<style>
  .stApp {{background:{SURFACE};}}
  .block-container {{padding-top:1.3rem; padding-bottom:2rem; max-width:1560px;}}
  html, body, [class*="css"] {{font-family:"Inter","Segoe UI",system-ui,sans-serif;}}
  h1,h2,h3,h4,h5 {{color:{INK}; letter-spacing:-0.01em;}}
  h5 {{margin-top:.4rem;}}
  .hdr {{display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; flex-wrap:wrap;
         background:{PANEL}; border:1px solid {GRID}; border-radius:14px; padding:1rem 1.25rem; margin-bottom:1rem;}}
  .hdr .eyebrow {{color:{ACCENT}; font-size:.75rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;}}
  .hdr .t {{font-size:1.7rem; font-weight:750; color:{INK}; line-height:1.2;}}
  .hdr .s {{color:{INK2}; font-size:.9rem; margin-top:.2rem;}}
  .pill {{display:inline-block; padding:.2rem .65rem; border-radius:999px; font-size:.74rem; font-weight:600;
          border:1px solid {GRID}; color:{INK2}; background:{PANEL}; margin:.15rem .2rem .15rem 0; white-space:nowrap;}}
  .pill.ok {{color:#0f7a52; border-color:#bfe6d6; background:#f1faf6;}}
  .pill.bad {{color:#a5281b; border-color:#f1c6c0; background:#fdf3f2;}}
  .pill.info {{color:#1d5fae; border-color:#c9dcf3; background:#f2f7fd;}}
  .pill.warn {{color:#8a5a00; border-color:#f0dcaa; background:#fdf8ec;}}
  .kpi {{background:{PANEL}; border:1px solid {GRID}; border-radius:12px; padding:.8rem 1rem; height:100%;
         position:relative; overflow:hidden; box-shadow:var(--e1);
         transition:box-shadow var(--t) var(--ease), transform var(--t) var(--ease);}}
  .kpi:hover {{box-shadow:var(--e3); transform:translateY(-2px);}}
  .kpi::before {{content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--acc,{GRID});}}
  .kpi .l {{color:{INK2}; font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; font-weight:600;}}
  .kpi .v {{color:{INK}; font-size:1.5rem; font-weight:750; margin-top:.15rem; font-variant-numeric:tabular-nums;}}
  .kpi .d {{color:{MUTED}; font-size:.79rem; margin-top:.1rem;}}
  .card {{background:{PANEL}; border:1px solid {GRID}; border-radius:12px; padding:1rem 1.15rem; margin-bottom:.6rem;}}
  .card h6 {{margin:0 0 .45rem 0; font-size:.8rem; text-transform:uppercase; letter-spacing:.05em; color:{INK2};}}
  .note {{color:{INK2}; font-size:.86rem; line-height:1.55;}}
  .steps {{margin:.2rem 0 0 1.1rem; padding:0; color:{INK2}; font-size:.87rem; line-height:1.6;}}
  .flow {{display:flex; align-items:stretch; gap:.4rem; flex-wrap:wrap; margin:.3rem 0 .6rem 0;}}
  .flow .box {{flex:1 1 120px; background:#f2f7fd; border:1px solid #c9dcf3; border-radius:10px; padding:.55rem .6rem;
               text-align:center; font-size:.8rem; color:{INK};}}
  .flow .box b {{display:block; font-size:.86rem;}}
  .flow .box.alt {{background:#fdf6f2; border-color:#f3d3c3;}}
  .flow .box.out {{background:#f1faf6; border-color:#bfe6d6;}}
  .flow .arr {{align-self:center; color:{MUTED}; font-size:1.1rem;}}
  .swatch {{display:inline-block; width:.7rem; height:.7rem; border-radius:3px; margin-right:.4rem; vertical-align:-1px;}}
  div[data-testid="stTabs"] button p {{font-size:.93rem; font-weight:600;}}
  .tree {{overflow-x:auto; padding:.4rem 0 1rem 0;}}
  .troot {{margin:0 auto; width:fit-content; max-width:680px; text-align:center; background:{INK}; border-radius:12px; padding:.7rem 1.3rem;}}
  .troot .tt {{color:#fff; font-size:1.1rem;}} .troot .ts {{color:#d6d5d0;}}
  .tstem {{width:2px; height:18px; background:{MUTED}; margin:0 auto;}}
  .tbranches {{display:grid; grid-template-columns:repeat(4, minmax(255px, 1fr)); gap:.9rem; border-top:2px solid {MUTED};
               padding-top:18px; min-width:1080px; margin:0 12.5%; position:relative;}}
  .tbranches {{margin:0;}}
  .tbranch {{position:relative;}}
  .tbranch::before {{content:""; position:absolute; top:-18px; left:50%; width:2px; height:18px; background:{MUTED};}}
  .thead {{background:#eef3fa; border:1px solid #c9dcf3; border-radius:10px; padding:.55rem .7rem; font-weight:700; color:{INK};
           text-align:center; font-size:.95rem;}}
  .tkids {{border-left:2px solid {GRID}; margin:0 0 0 .9rem; padding:.5rem 0 0 .9rem;}}
  .tnode {{position:relative; background:{PANEL}; border:1px solid {GRID}; border-left:4px solid var(--acc); border-radius:10px;
           padding:.5rem .65rem; margin-bottom:.55rem; box-shadow:var(--e1);
           transition:box-shadow var(--t) var(--ease), transform var(--t) var(--ease);}}
  .tnode:hover {{box-shadow:var(--e2); transform:translateX(2px);}}
  .tnode::before {{content:""; position:absolute; left:calc(-.9rem - 6px); top:1.1rem; width:calc(.9rem + 2px); height:2px; background:{GRID};}}
  .tt {{font-weight:700; color:{INK}; font-size:.88rem;}}
  .ts {{color:{INK2}; font-size:.76rem; line-height:1.4; margin-top:.1rem; font-weight:400;}}
  .chips {{margin-top:.3rem; clear:both;}}
  .chip {{display:inline-block; font-size:.7rem; font-weight:600; padding:.08rem .45rem; border-radius:6px; background:#f1f1ee;
          color:{INK2}; margin:.12rem .2rem 0 0; font-variant-numeric:tabular-nums;}}
  .chip.up {{background:#e8f6ef; color:#0f7a52;}} .chip.down {{background:#fbeceb; color:#a5281b;}}
  section[data-testid="stSidebar"] {{background:{PANEL}; border-right:1px solid {GRID};}}

  /* ---- elevation & interaction system --------------------------------------------------------
     Shadows are tinted from the warm ink (not pure black) so they sit naturally on the off-white surface.
     e1 = resting, e2 = raised / hover, e3 = lifted (hover on large cards), e-in = pressed / inset field. */
  :root {{
    --sh: 34, 30, 22;
    --e1: 0 1px 2px rgba(var(--sh), .06), 0 1px 3px -1px rgba(var(--sh), .05);
    --e2: 0 2px 4px rgba(var(--sh), .05), 0 6px 16px -4px rgba(var(--sh), .10);
    --e3: 0 4px 8px rgba(var(--sh), .05), 0 16px 32px -10px rgba(var(--sh), .16);
    --e-in: inset 0 1px 2px rgba(var(--sh), .08);
    --ring: 0 0 0 3px rgba(42, 120, 214, .28);
    --ease: cubic-bezier(.22, 1, .36, 1);
    --t: 180ms;
  }}
  .hdr {{box-shadow:var(--e2);}}
  .card {{box-shadow:var(--e1);}}
  .troot {{box-shadow:var(--e2);}}
  .thead {{box-shadow:var(--e1);}}
  .pill {{box-shadow:0 1px 1px rgba(var(--sh), .05);}}
  .flow .box {{box-shadow:var(--e1); transition:box-shadow var(--t) var(--ease), transform var(--t) var(--ease);}}
  .flow .box:hover {{box-shadow:var(--e2); transform:translateY(-1px);}}

  /* buttons: st.button, st.download_button, First/Previous/Next, Re-verify */
  .stButton button, .stDownloadButton button, [data-testid="stDownloadButton"] button {{
    background:{PANEL}; border:1px solid {GRID}; border-radius:10px; color:{INK}; font-weight:600;
    box-shadow:var(--e1);
    transition:box-shadow var(--t) var(--ease), transform var(--t) var(--ease), border-color var(--t) var(--ease),
               background-color var(--t) var(--ease);}}
  .stButton button:hover:not(:disabled), [data-testid="stDownloadButton"] button:hover:not(:disabled) {{
    border-color:#cfcdc6; color:{INK}; box-shadow:var(--e2); transform:translateY(-1px);}}
  .stButton button:active:not(:disabled), [data-testid="stDownloadButton"] button:active:not(:disabled) {{
    transform:translateY(0) scale(.98); box-shadow:var(--e-in); background:#fbfbfa; transition-duration:60ms;}}
  .stButton button:focus-visible, [data-testid="stDownloadButton"] button:focus-visible {{
    outline:none; box-shadow:var(--e1), var(--ring);}}
  .stButton button:disabled {{box-shadow:none; opacity:.5;}}

  /* pills (strategy picker) and segmented control (chart units) */
  [data-testid^="stBaseButton-pills"], [data-testid^="stBaseButton-segmented_control"] {{
    box-shadow:var(--e1);
    transition:box-shadow var(--t) var(--ease), transform var(--t) var(--ease), background-color var(--t) var(--ease);}}
  [data-testid^="stBaseButton-pills"]:hover, [data-testid^="stBaseButton-segmented_control"]:hover {{
    box-shadow:var(--e2); transform:translateY(-1px);}}
  [data-testid^="stBaseButton-pills"]:active, [data-testid^="stBaseButton-segmented_control"]:active {{
    transform:scale(.97); box-shadow:var(--e-in); transition-duration:60ms;}}
  [data-testid="stBaseButton-pillsActive"], [data-testid="stBaseButton-segmented_controlActive"] {{
    background:#f2f7fd; border-color:#c9dcf3; color:#1d5fae;
    box-shadow:inset 0 1px 2px rgba(29, 95, 174, .10), 0 1px 2px rgba(29, 95, 174, .08);}}
  [data-testid^="stBaseButton-pills"]:focus-visible, [data-testid^="stBaseButton-segmented_control"]:focus-visible {{
    outline:none; box-shadow:var(--e1), var(--ring);}}

  /* tabs */
  div[data-testid="stTabs"] [role="tablist"] {{gap:.15rem;}}
  div[data-testid="stTabs"] button[role="tab"] {{border-radius:8px 8px 0 0; padding:0 .7rem;
    transition:background-color var(--t) var(--ease), box-shadow var(--t) var(--ease);}}
  div[data-testid="stTabs"] button[role="tab"]:hover {{background:{PANEL}; box-shadow:0 -1px 0 {GRID} inset, var(--e1);}}
  div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{background:{PANEL}; box-shadow:var(--e1);}}
  div[data-testid="stTabs"] button[role="tab"]:focus-visible {{outline:none; box-shadow:var(--ring);}}

  /* input fields: number / text / select / multiselect sit slightly inset, lift a ring on focus */
  [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {{
    box-shadow:var(--e-in); border-radius:10px; transition:box-shadow var(--t) var(--ease);}}
  [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {{box-shadow:var(--e-in), var(--ring);}}
  [data-testid="stNumberInput"] button {{transition:background-color var(--t) var(--ease);}}

  /* slider thumbs (period, decision date, tamper block) */
  [data-testid="stSlider"] [role="slider"] {{box-shadow:0 1px 3px rgba(var(--sh), .25), 0 0 0 4px rgba(42, 120, 214, .10);
    transition:box-shadow var(--t) var(--ease), transform var(--t) var(--ease);}}
  [data-testid="stSlider"] [role="slider"]:hover {{transform:scale(1.12);
    box-shadow:0 2px 6px rgba(var(--sh), .28), 0 0 0 6px rgba(42, 120, 214, .14);}}
  [data-testid="stSlider"] [role="slider"]:active, [data-testid="stSlider"] [role="slider"]:focus-visible {{
    outline:none; box-shadow:0 2px 6px rgba(var(--sh), .28), var(--ring);}}

  /* containers: charts, tables, expanders, alerts */
  [data-testid="stPlotlyChart"] {{background:{PANEL}; border:1px solid {GRID}; border-radius:12px; padding:.35rem;
    box-shadow:var(--e1); transition:box-shadow var(--t) var(--ease);}}
  [data-testid="stPlotlyChart"]:hover {{box-shadow:var(--e2);}}
  [data-testid="stDataFrame"] {{border-radius:12px; box-shadow:var(--e1);}}
  [data-testid="stExpander"] details {{background:{PANEL}; border-radius:12px; box-shadow:var(--e1);
    transition:box-shadow var(--t) var(--ease);}}
  [data-testid="stExpander"] details:hover {{box-shadow:var(--e2);}}
  [data-testid="stExpander"] summary:focus-visible {{outline:none; box-shadow:var(--ring); border-radius:12px;}}
  [data-testid="stAlertContainer"] {{border-radius:12px; box-shadow:var(--e1);}}
  section[data-testid="stSidebar"] {{box-shadow:1px 0 0 {GRID}, 8px 0 24px -16px rgba(var(--sh), .18);}}

  /* browser surfaces */
  ::selection {{background:rgba(42, 120, 214, .18); color:{INK};}}
  * {{scrollbar-width:thin; scrollbar-color:#cfcdc6 transparent;}}

  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{transition-duration:0ms !important; animation-duration:0ms !important;}}
    .kpi:hover, .tnode:hover, .flow .box:hover, .stButton button:hover, [data-testid="stSlider"] [role="slider"]:hover,
    [data-testid^="stBaseButton-pills"]:hover, [data-testid^="stBaseButton-segmented_control"]:hover {{transform:none;}}
  }}
</style>""", unsafe_allow_html=True)


# ================================================================================ data loading
def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8").replace("NaN", "null"))


def _newest_forward():
    """Newest verified forward update written by cost_forward.py (read-only). None if absent or its checks failed."""
    files = sorted(RES.glob("forward_*_summary.json"), key=lambda p: _j(p)["data_end"])
    if not files:
        return None
    s = _j(files[-1]); base = str(files[-1])[: -len("_summary.json")]
    if not all(v is True for k, v in s.get("review_window_checks", {}).items() if k.endswith("_on_common_dates")):
        return None
    return {"summary": s, "equity": pd.read_csv(base + "_review_equity.csv", index_col=0, parse_dates=True),
            "signals": pd.read_csv(base + "_signals.csv", index_col=0, parse_dates=True),
            "prices": pd.read_csv(CP / s["data_dir"] / "COST_1D.csv", index_col=0, parse_dates=True)}


REVIEW_END = pd.Timestamp("2026-11-30")      # last day of the investment window (valued at its close, nothing sold)
FWD_MAP = {"Buy & Hold": "v2 Buy & Hold (headline)", "Track A": "Track A · agents + judge", "Track B": "Track B · vol-targeted",
           "Donchian 20/10": "Donchian 20/10", "SMA50 vol-target": "SMA50 vol-target", "Track C": "Track C · LSTM + 4 agents"}


def _extend_review(E, pA, pB, data_end):
    """Append the sessions after the locked review data end, taken from the newest forward update.
    The locked octnov_* files are not changed. The forward curves were checked by cost_forward.py to equal the locked run on
    common dates; here we re-check that before appending anything (display only)."""
    F = _newest_forward()
    if F is None:
        return E, pA, pB, data_end
    fe, fs = F["equity"], F["signals"]
    common = E.index.intersection(fe.index)
    for k, fk in FWD_MAP.items():
        if fk not in fe or not np.allclose(E.loc[common, k].values, fe.loc[common, fk].values, rtol=1e-9):
            return E, pA, pB, data_end                      # mismatch -> show only the locked data
    new = fe.index[(fe.index > E.index[-1]) & (fe.index <= REVIEW_END)]   # the investment window ends at the 30 Nov close
    if len(new):
        add = pd.DataFrame({k: fe.loc[new, fk] for k, fk in FWD_MAP.items()}, index=new)
        E = pd.concat([E, add])
    ns = fs.index[(fs.index > pA.index[-1]) & (fs.index < REVIEW_END)]    # a decision at the 30 Nov close is forward
    if len(ns):
        a = fs.loc[ns, ["p_sell", "p_hold", "p_buy", "fwd_ret", "label"]].copy()
        for c in ("theta", "atr_extreme", "train_majority"):
            a[c] = pA[c].iloc[-1]                           # same single refit at 2026-10-01 -> same constants
        b = fs.loc[ns, ["p_up", "y", "fwd"]].copy(); b["train_up_share"] = pB["train_up_share"].iloc[-1]
        pA, pB = pd.concat([pA, a]), pd.concat([pB, b])
    return E, pA, pB, str(min(pd.Timestamp(F["summary"]["data_end"]), REVIEW_END).date())


@st.cache_data(show_spinner=False, ttl=300)   # re-read new forward data / ledger blocks
def load_review():
    """Review-window test (cost_project/cost_octnov.py): USD 1M on 2026-10-01, one refit at that boundary,
    extended with the sessions after the locked data end from the newest verified forward update."""
    R = _j(RES / "octnov_summary.json"); o = R["portfolio"]
    e = pd.read_csv(RES / "octnov_equity.csv", index_col=0, parse_dates=True)
    E = pd.DataFrame({"Buy & Hold": e["Buy&Hold"], "Track A": e["Track A FULL"], "Track A (NN only)": e["Track A NN"],
                      "Track A (AMD only)": e["Track A AMD"], "Track B": e["Track B"], "Donchian 20/10": e["Donchian 20/10"],
                      "SMA50 vol-target": e["SMA50 vol-target"]}).dropna(how="all")
    E["Track C"] = pd.read_csv(RES / "C_octnov_equity.csv", index_col=0, parse_dates=True)["Track C"].reindex(E.index)
    locked_end = R["data_end"]
    v2s = _j(RES / "octnov_v2_summary.json")["result"]
    S = {"trackA": {"portfolio": {"FULL": o["Track A FULL"], "NN": o["Track A NN"], "AMD": o["Track A AMD"],
                                  "shuffled_FULL": o["Track A FULL shuffled"]},
                    "refits": [{"year": "refit at 2026-10-01", **R["refit_A"]}]},
         "trackB": {"portfolio": {"Model": o["Track B"], "Donchian 20/10": o["Donchian 20/10"],
                                  "SMA50 vol-target (no model)": o["SMA50 vol-target"], "Buy&Hold": {**o["Buy&Hold"], **v2s}},
                    "refits": [{"year": "refit at 2026-10-01", **R["refit_B"]}]},
         "pending_forward_signal": R["pending_forward_signal"], "data_end": R["data_end"]}
    pA = pd.read_csv(RES / "octnov_A_predictions.csv", index_col=0, parse_dates=True)
    pB = pd.read_csv(RES / "octnov_B_predictions.csv", index_col=0, parse_dates=True)
    E, pA, pB, S["data_end"] = _extend_review(E, pA, pB, R["data_end"])
    S["locked_data_end"] = locked_end
    log = pd.read_csv(RES / "octnov_A_FULL_daily_log.csv", parse_dates=["decision_date", "fill_date"])
    return S, E, pA, pB, log


@st.cache_data(show_spinner=False, ttl=300)   # re-read new forward data / ledger blocks
def load_window(w):
    if w == "review":
        return load_review()
    S = _j(RES / f"summary_{w}.json")
    eA = pd.read_csv(RES / f"A_{w}_equity.csv", index_col=0, parse_dates=True)
    eB = pd.read_csv(RES / f"B_{w}_equity.csv", index_col=0, parse_dates=True)
    E = pd.DataFrame({"Buy & Hold": eA["Buy&Hold"], "Track A": eA["FULL"], "Track A (NN only)": eA["NN"],
                      "Track A (AMD only)": eA["AMD"], "Track B": eB["Model"],
                      "Donchian 20/10": eB["Donchian 20/10"], "SMA50 vol-target": eB["SMA50 vol-target (no model)"]}).dropna(how="all")
    E["Track C"] = pd.read_csv(RES / f"C_{w}_equity.csv", index_col=0, parse_dates=True)["Track C"].reindex(E.index)
    pA = pd.read_csv(RES / f"A_{w}_predictions.csv", index_col=0, parse_dates=True)
    pB = pd.read_csv(RES / f"B_{w}_predictions.csv", index_col=0, parse_dates=True)
    log = pd.read_csv(RES / f"A_{w}_FULL_daily_log.csv", parse_dates=["decision_date", "fill_date"])
    return S, E, pA, pB, log


@st.cache_data(show_spinner=False, ttl=300)   # re-read new forward data / ledger blocks
def load_static():
    px_ = pd.read_csv(DATA / "COST_1D.csv", index_col=0, parse_dates=True)
    cfg = {k: _j(FROZEN / f"config_{k}.json") for k in ("A", "B", "v2")}
    lock = _j(FROZEN / "HOLDOUT_LOCK.json") if (FROZEN / "HOLDOUT_LOCK.json").exists() else {}
    olock = _j(FROZEN / "OCTNOV_LOCK.json") if (FROZEN / "OCTNOV_LOCK.json").exists() else {}
    rep = _j(DATA / "data_report.json")
    v2 = _j(RES / "summary_holdout_v2.json")
    v2sel = pd.read_csv(RES / "v2_selection_2012_2020.csv")
    sA, sB = pd.read_csv(RES / "A_validation_search.csv"), pd.read_csv(RES / "B_validation_search.csv")
    v2log = pd.read_csv(RES / "octnov_v2_daily_log.csv", parse_dates=["decision_date", "fill_date"])
    F = _newest_forward()
    if F is not None:                                        # prices after the frozen end (same total-return scale)
        fp = F["prices"]; com = px_.index.intersection(fp.index)[-60:]
        if np.allclose(px_.loc[com, ["Open", "Close"]].values, fp.loc[com, ["Open", "Close"]].values, rtol=1e-6):
            px_ = pd.concat([px_, fp.loc[fp.index > px_.index[-1], px_.columns]])
    v2log = _extend_v2log(v2log)
    return px_, cfg, lock, olock, rep, v2, v2sel, sA, sB, v2log


def _extend_v2log(v2log):
    """Add the headline decisions logged in blockchain_ledger.json after the locked v2 log (DECISION/FILL blocks merged per date)."""
    try:
        chain = _j(ROOT / "blockchain_ledger.json")
    except Exception:
        return v2log
    rows = {}
    for b in chain:
        d = b["data"]
        if (d.get("agent_id") != "COST-V2-SELECTED" or d.get("block_type") == "REVIEW_END"
                or pd.Timestamp(d["datetime"]) <= v2log.decision_date.max()):
            continue
        rows.setdefault(d["datetime"], {}).update(d)
    add = []
    for dt, d in sorted(rows.items()):
        mv = d.get("model_views_info_only", {}); pa = mv.get("trackA_probs", {})
        add.append({"decision_date": pd.Timestamp(dt), "fill_date": pd.Timestamp(d["fill_date"]) if d.get("fill_date") else pd.NaT,
                    "action": d.get("action"), "quantity": d.get("quantity"), "price": d.get("price"),
                    "units": d.get("units_held"), "cash": d.get("cash"), "portfolio_before": d.get("portfolio_before"),
                    "portfolio_after": d.get("portfolio_after"), "trackA_p_sell": pa.get("SELL"), "trackA_p_hold": pa.get("HOLD"),
                    "trackA_p_buy": pa.get("BUY"), "trackB_p_up": mv.get("trackB_p_up")})
    return pd.concat([v2log, pd.DataFrame(add)], ignore_index=True) if add else v2log


def block_hash(b):
    return hashlib.sha256(json.dumps({"index": b["index"], "data": b["data"], "prev_hash": b["prev_hash"]},
                                     sort_keys=True, default=str).encode()).hexdigest()


@st.cache_data(show_spinner=False)
def load_chain(path, mtime):
    chain = _j(path)
    status = [bool(b["hash"] == block_hash(b) and (i == 0 or b["prev_hash"] == chain[i - 1]["hash"])) for i, b in enumerate(chain)]
    return chain, [b["index"] for b, ok in zip(chain, status) if not ok], status


@st.cache_data(show_spinner=False)
def load_project(path, mtime):
    sys.path.insert(0, str(ROOT))
    import project_ledger as pl          # the project's own validator (read-only use: no add/save calls)
    bc = pl.Blockchain(path, snapshots=False)
    ok, msg = bc.is_valid()
    return [b.to_dict() for b in bc.chain], ok, msg


# ================================================================ model-free rules (computed live)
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


@st.cache_data(show_spinner=False, ttl=300)   # re-read new forward data / ledger blocks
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


@st.cache_data(show_spinner=False, ttl=300)   # re-read new forward data / ledger blocks
def trackc_events(w):
    """Track C decisions per window. Review: newest forward run (continuous portfolio since 1 Oct, same as the ledger),
    else the locked Oct–Nov file. Columns: decision_date, fill_date, forecast_mu_%, risk_target_weight, action, ..."""
    if w == "review":
        fs = sorted(RES.glob("forward_*_trackC_events.csv"))
        f = fs[-1] if fs else RES / "C_octnov_events.csv"
    else:
        f = RES / f"C_{w}_events.csv"
    return pd.read_csv(f, parse_dates=["decision_date", "fill_date"])


def trackc_forward_curve():
    """Track C paper portfolio after the review window: the same continuous portfolio as the ledger, marked at every close
    from 30 Nov (= the review final value) to the newest session. Read from the newest forward run committed by the cloud
    job (results/forward_<end>_trackC_events.csv + its price file). None if absent or its checks failed."""
    F = _newest_forward()
    if F is None:
        return None
    ev = trackc_events("review")
    ev = ev[ev.fill_date.notna()].sort_values("fill_date").drop_duplicates("fill_date", keep="last")
    px = F["prices"]["Close"]; px = px[px.index >= REVIEW_END]
    if len(px) < 2 or ev.empty:
        return None
    hold = ev.set_index("fill_date")[["units_after", "cash_after"]].reindex(px.index, method="ffill")
    return (hold.units_after * px + hold.cash_after).dropna()


def trackc_accuracy(w, pB_):
    """Direction accuracy of the LSTM forecast (sign of mu vs the realised next open-to-open return) and the
    'always up' baseline, on decisions whose outcome is known. Same target as Track B (fwd)."""
    if w == "review":
        ev = trackc_events(w).set_index("decision_date")
        mu = ev["forecast_mu_%"].reindex(pB_.index); fwd = pB_.fwd
    else:
        pr = pd.read_csv(RES / f"C_{w}_predictions.csv", index_col=0, parse_dates=True); mu, fwd = pr.mu, pr.fwd
    ok = mu.notna() & fwd.notna()
    if not ok.any():
        return np.nan, np.nan, 0
    return float(((mu[ok] > 0) == (fwd[ok] > 0)).mean()), float((fwd[ok] > 0).mean()), int(ok.sum())


def positions(w):
    """Target exposure (0–1) chosen at each decision close, per strategy. Track A = actual exposure after its decision."""
    px = load_static()[0]; S_, E_, pA_, pB_, log_ = load_window(w); idx = pB_.index
    c = px.Close; lr = np.log(c).diff()
    volw = (VOL_TARGET / (lr.rolling(20).std() * np.sqrt(252))).clip(upper=1.0)
    hi, lo = px.High.rolling(20).max().shift(1), px.Low.rolling(10).min().shift(1)
    don, p_ = [], 0.0
    for t in px.index:
        p_ = 1.0 if c[t] > hi[t] else (0.0 if c[t] < lo[t] else p_); don.append(p_)
    don = pd.Series(don, index=px.index)
    lg = log_.set_index("decision_date")
    a_exp = (lg.units * c.reindex(lg.index) / lg.equity).clip(0, 1).reindex(idx)
    after = idx > lg.index.max()                             # forward sessions: no Track A log rows
    if after.any() and E_["Track A"].loc[lg.index.max():].nunique() == 1:
        a_exp[after] = 0.0                                   # equity unchanged since the log end -> still in cash
    evc = trackc_events(w).set_index("decision_date").risk_target_weight
    evc = evc[~evc.index.duplicated()].reindex(idx).ffill().fillna(0.0)
    return pd.DataFrame({"Track C": evc, "Buy & Hold": 1.0, "Track A": a_exp,
                         "Track B": ((pB_.p_up > 0.5).astype(float) * volw.reindex(idx)).fillna(0.0),
                         "5-day momentum": mom_signal(c).reindex(idx),
                         "Donchian 20/10": don.reindex(idx),
                         "SMA50 vol-target": ((c > c.rolling(50).mean()).astype(float) * volw).reindex(idx)}, index=idx)


# ===================================================================================== metrics
def perf(eq):
    eq = eq.dropna()
    if len(eq) < 2:
        return {k: np.nan for k in ("Final value", "Return", "CAGR", "Sharpe", "Max drawdown", "Volatility")}
    r = eq.pct_change().dropna(); dd = eq / eq.cummax() - 1
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    sh = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
    return {"Final value": eq.iloc[-1], "Return": eq.iloc[-1] / eq.iloc[0] - 1,
            "CAGR": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1, "Sharpe": sh, "Max drawdown": dd.min(),
            "Volatility": r.std() * np.sqrt(252)}


def cls_metrics(pA, pB):
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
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


# ======================================================================== formatting & charts
num = lambda x, d=2: "—" if x is None or pd.isna(x) else f"{x:.{d}f}"
pct = lambda x, d=1: "—" if x is None or pd.isna(x) else f"{100 * x:.{d}f}%"
spct = lambda x, d=1: "—" if x is None or pd.isna(x) else f"{100 * x:+.{d}f}%"
usd = lambda x: "—" if x is None or pd.isna(x) else (f"${x / 1e6:,.2f}M" if abs(x) >= 1e6 else f"${x:,.0f}")


def kpi(col, label, value, delta="", acc=None):
    col.markdown(f'<div class="kpi" style="--acc:{acc or GRID}"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="d">{delta}</div></div>', unsafe_allow_html=True)


def base_fig(h=420, ytitle=None, yfmt=None):
    f = go.Figure()
    f.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                    font=dict(color=INK2, size=12), hovermode="x unified",
                    hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(color=INK)),
                    legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"),
                    xaxis=dict(showgrid=False, linecolor=GRID, ticks="outside", tickcolor=GRID),
                    yaxis=dict(gridcolor=GRID, zeroline=False, title=ytitle, tickformat=yfmt))
    return f


def end_labels(f, items, fmt, gap_frac=0.075, rmargin=215):
    """Direct labels at the right end of each line (colour dot = identity, text in ink); collisions pushed apart."""
    if not items:
        return f
    ys = [it[2] for it in items]
    allv = [v for tr in f.data for v in (tr.y if tr.y is not None else []) if pd.notna(v)]
    lo, hi = min(ys + allv), max(ys + allv)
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


def swatch(k):
    return f'<span class="swatch" style="background:{COL.get(k, MUTED)}"></span>'


# ================================================================================= global state
px_, cfg, lock, olock, rep, v2, v2sel, searchA, searchB, v2log = load_static()
chain_path, proj_path = ROOT / "blockchain_ledger.json", ROOT / "project_ledger.json"
chain, bad_blocks, chain_status = load_chain(str(chain_path), chain_path.stat().st_mtime)
proj_chain, proj_ok, proj_msg = load_project(str(proj_path), proj_path.stat().st_mtime)
N_FEAT_A = len(q.ALL_FEATURES)

with st.sidebar:
    st.markdown("### 📈 COST · Costco Wholesale")
    st.caption("NASDAQ: COST · daily bars, split- & dividend-adjusted")
    wname = st.radio("Evaluation window", list(WINDOWS), index=0,
                     help="Review test = the professor's simulation: fresh USD 1M cash on 1 Oct 2026, models refit once on "
                          "data before that date. The other two windows are the longer out-of-sample tests.")
    W = WINDOWS[wname]
    invest = st.number_input("Starting capital (USD)", min_value=10_000, max_value=100_000_000, value=START_USD, step=50_000,
                             help="All strategies were simulated with USD 1M. Costs are proportional (0.10% fee + 0.05% "
                                  "slippage) and position sizes are fractions of equity, so results scale linearly.")
    SCALE = invest / START_USD
    units_mode = st.segmented_control("Chart units", ["Value ($)", "Return (%)"], default="Value ($)",
                                      help="Show portfolio curves in dollars or as cumulative return from the period start.")
    units_mode = units_mode or "Value ($)"

S, E_full, pA_full, pB_full, log_full = load_window(W)
eq_mom, s_mom, acc_mom, up_mom, trades_mom, audit_mom = momentum(W)
E_full = E_full.copy(); E_full["5-day momentum"] = eq_mom.reindex(E_full.index)
E_full = E_full * SCALE
POS_full = positions(W)

with st.sidebar:
    dts = list(E_full.index)
    period = st.select_slider("Period", options=dts, value=(dts[0], dts[-1]), format_func=lambda d: f"{d:%d %b %Y}",
                              help="Zoom every chart, KPI and table to a sub-period. Portfolio values are rebased so each "
                                   "strategy starts the period with the chosen capital.")
    d0, d1 = period
    sub = (d0, d1) != (dts[0], dts[-1])
    if sub:
        st.caption("Sub-period selected — values rebased to the period start.")
    st.markdown("---")
    st.markdown("**Integrity (verified at load)**")
    st.markdown(f'Decision ledger <span class="pill {"ok" if not bad_blocks else "bad"}">'
                f'{"VALID" if not bad_blocks else "BROKEN"} · {len(chain)} blocks</span>', unsafe_allow_html=True)
    st.markdown(f'Project ledger <span class="pill {"ok" if proj_ok else "bad"}">'
                f'{"VALID" if proj_ok else "BROKEN"} · {len(proj_chain)} blocks</span>', unsafe_allow_html=True)
    st.markdown(f'Final-test lock <span class="pill {"ok" if lock else "bad"}">{"LOCKED" if lock else "MISSING"}</span>'
                f' Review lock <span class="pill {"ok" if olock else "bad"}">{"LOCKED" if olock else "MISSING"}</span>',
                unsafe_allow_html=True)
    st.caption(f"Data SHA-256 {rep['COST']['sha256'][:12]}… · {rep['COST']['rows']:,} rows to {rep['COST']['end']}")
    st.markdown("---")
    st.markdown("""<div class="note"><b>Protocol</b><br>Train ≤ 2011 · Validation 2012–2015 (all tuning)<br>
    Confirmation 2016–2020 (no retuning)<br>Final test 2021 → Nov 2026 (run once)<br>
    Review 1 Oct → 30 Nov 2026 (USD 1M cash, refit before 1 Oct)<br>
    Costs 0.10% fee + 0.05% slippage per side · fills at next open</div>""", unsafe_allow_html=True)

# ---- period slicing (everything below uses these) ------------------------------------------------
E = E_full.loc[d0:d1]
if sub:
    E = E / E.iloc[0] * invest
pA, pB = pA_full.loc[d0:d1], pB_full.loc[d0:d1]
log = log_full[(log_full.decision_date >= d0) & (log_full.decision_date <= d1)]
POS = POS_full.loc[d0:d1]
P = {k: perf(E[k]) for k in E}
bh, ta = P["Buy & Hold"], P["Track A"]
A_, B_, cmA, cmB, nA, nB = cls_metrics(pA, pB)
WLABEL = {"review": "Review test · fresh USD 1M on 1 Oct 2026", "holdout": "Out-of-sample · run once, locked",
          "confirm": "Out-of-sample confirmation"}[W]
HEAD = "Track C"      # main strategy since 2026-12-01 (post-hoc choice; pre-registered v2 = Buy & Hold, kept as benchmark)
tc = P["Track C"]
C_ACC, C_UP, C_N = trackc_accuracy(W, pB)


def series_y(sr):
    return sr / sr.dropna().iloc[0] - 1 if units_mode == "Return (%)" else sr


YFMT = (".0%", lambda v: spct(v)) if units_mode == "Return (%)" else ("$,.3s", lambda v: f"${v:,.0f}")

# ======================================================================================== header
st.markdown(f"""<div class="hdr"><div><div class="eyebrow">Final project · leakage-free prediction bot</div>
<div class="t">COST — Research &amp; Decision Dashboard</div>
<div class="s">Main strategy: Track C — LSTM forecaster + 4 agents · MLP (Track A) and boosting (Track B) for comparison · buy &amp; hold benchmark ·
{wname.split('·')[0].strip()} · {E.index[0]:%d %b %Y} → {E.index[-1]:%d %b %Y} · start {usd(invest)}, costs included</div></div>
<div><span class="pill info">{WLABEL}</span><span class="pill warn">Hypothetical backtest — not live trading</span></div></div>""",
            unsafe_allow_html=True)

tabs = st.tabs(["🏠 Overview", "🏁 Strategy arena (Oct–Nov)", "🌳 Model map", "🧭 Strategy guide", "🧠 Model insights", "🔎 Decision inspector", "⛓️ Ledger & integrity",
                "📡 Live signal", "📚 Methodology"])

# ==================================================================================== 1. OVERVIEW
with tabs[0]:
    if W == "review":                                        # investment window status (1 Oct -> 30 Nov 2026 close)
        if E_full.index.max() >= REVIEW_END:
            fin = E_full["Track C"].loc[REVIEW_END]
            st.success(f"Investment window closed at the 30 Nov 2026 close. Track C (LSTM + 4 agents) bought at the 2 Oct open "
                       f"and kept the position (nothing sold): {usd(invest)} on 1 Oct → **{usd(fin)}** ({spct(fin / invest - 1)}). "
                       f"The same Track C portfolio continues as the forward paper test (📡 Live signal tab).")
        else:
            st.info(f"Investment window running: 1 Oct → 30 Nov 2026 close. Latest close {E_full.index.max():%d %b %Y}.")
    c = st.columns(6)
    tb = P["Track B"]
    if W == "review":
        kpi(c[0], "Track C final value", usd(tc["Final value"]), f"main strategy · buy & hold {usd(bh['Final value'])}", COL[HEAD])
        kpi(c[1], "Track C return", spct(tc["Return"]), f"Track B {spct(tb['Return'])} · Track A {spct(ta['Return'])}", COL[HEAD])
        kpi(c[2], "Sharpe (annualised)", num(tc["Sharpe"]), f"buy & hold {num(bh['Sharpe'])}", COL[HEAD])
        kpi(c[3], "Max drawdown", pct(tc["Max drawdown"]), f"buy & hold {pct(bh['Max drawdown'])}", COL[HEAD])
        evr = trackc_events("review"); evr = evr[evr.decision_date < REVIEW_END]
        buys = evr[evr.action != "HOLD"]
        kpi(c[4], "Trades", f"{len(buys)} " + (buys.action.iloc[0] if len(buys) == 1 else "trades"),
            (f"{buys.fill_date.iloc[0]:%d %b} open · then held" if len(buys) else "no trade"), COL[HEAD])
        kpi(c[5], "Track C direction acc.", pct(C_ACC), f"always-up {pct(C_UP)} · {C_N} days", COL[HEAD])
    else:
        kpi(c[0], "Track C final value", usd(tc["Final value"]), f"Buy & hold {usd(bh['Final value'])}", COL[HEAD])
        kpi(c[1], "Track C return", spct(tc["Return"]), f"Buy & hold {spct(bh['Return'])} · Track A {spct(ta['Return'])}", COL[HEAD])
        kpi(c[2], "Sharpe (annualised)", num(tc['Sharpe']), f"Buy & hold {num(bh['Sharpe'])}", COL[HEAD])
        kpi(c[3], "Max drawdown", pct(tc["Max drawdown"]), f"Buy & hold {pct(bh['Max drawdown'])}", COL[HEAD])
        kpi(c[4], "Avg. market exposure", pct(POS["Track C"].mean(), 0), f"Track A {pct(POS['Track A'].mean(), 0)}", COL[HEAD])
        kpi(c[5], "Track C direction acc.", pct(C_ACC), f"always-up {pct(C_UP)} · {C_N:,} days", COL[HEAD])
    st.write("")

    sel = st.pills("Strategies on the charts", MAIN + ["Track A (NN only)", "Track A (AMD only)"], selection_mode="multi",
                   default=["Track C", "Buy & Hold", "Track A", "Track B"], key="sel_strats",
                   help="Click to add or remove a strategy. NN-only and AMD-only are Track A ablations.")
    sel = [k for k in (sel or ["Track C"]) if k in E]

    l, r = st.columns([2.2, 1])
    with l:
        hl, hr = st.columns([3, 1])
        hl.markdown("##### Portfolio " + ("value" if units_mode == "Value ($)" else "cumulative return"))
        replay = hr.toggle("▶ Replay mode", help="Animate the period day by day (press Play under the chart).")
        if not replay:
            f = base_fig(450, None, YFMT[0])
            labs = []
            for k in sel:
                sr = series_y(E[k].dropna())
                f.add_trace(go.Scatter(x=sr.index, y=sr, name=k, line=dict(width=2.4 if k == HEAD else 2, color=COL.get(k, MUTED),
                                       dash=DASH.get(k, "solid")),
                                       hovertemplate="%{y:$,.0f}" if units_mode == "Value ($)" else "%{y:+.1%}"))
                labs.append((k, sr.index[-1], float(sr.iloc[-1]), COL.get(k, MUTED)))
            fwc = trackc_forward_curve() if (W == "review" and "Track C" in sel) else None
            if fwc is not None and len(fwc) > 1:             # forward paper decisions after 30 Nov (same portfolio as the ledger)
                fwc = fwc * SCALE
                fy = fwc / E["Track C"].dropna().iloc[0] - 1 if units_mode == "Return (%)" else fwc
                f.add_trace(go.Scatter(x=fy.index, y=fy, name="Track C · forward paper", line=dict(width=2.4, color=COL["Track C"], dash="dot"),
                                       hovertemplate="%{y:$,.0f}" if units_mode == "Value ($)" else "%{y:+.1%}"))
                f.add_vline(x=REVIEW_END, line=dict(color=MUTED, width=1, dash="dash"))
                f.add_annotation(x=REVIEW_END, y=1, yref="paper", text="review ends · forward paper →", showarrow=False,
                                 xanchor="left", yanchor="bottom", font=dict(size=11, color=MUTED))
                labs.append(("Track C now", fy.index[-1], float(fy.iloc[-1]), COL["Track C"]))
            end_labels(f, labs, YFMT[1])
            f.update_layout(showlegend=False)
            if fwc is not None and len(fwc) > 1:
                st.caption(f"Dotted: Track C after the review window, same paper portfolio as the ledger, marked at each close. "
                           f"Latest close {fwc.index[-1]:%d %b %Y}: **{usd(fwc.iloc[-1])}** ({spct(fwc.iloc[-1] / invest - 1)} since 1 Oct). "
                           f"Updated automatically by the nightly cloud run; hypothetical, not live trading.")
            if W != "review" and not sub:
                f.update_xaxes(rangeselector=dict(buttons=[dict(count=6, label="6M", step="month", stepmode="backward"),
                                                           dict(count=1, label="1Y", step="year", stepmode="backward"),
                                                           dict(count=3, label="3Y", step="year", stepmode="backward"),
                                                           dict(step="all", label="All")], y=1.08, x=0))
            st.plotly_chart(f, width="stretch")
        else:
            Y = pd.DataFrame({k: series_y(E[k]) for k in sel}).dropna(how="all")
            step = max(1, len(Y) // 80); ends = list(range(1, len(Y), step)) + [len(Y)]
            f = base_fig(450, None, YFMT[0])
            for k in sel:
                f.add_trace(go.Scatter(x=Y.index[:1], y=Y[k].iloc[:1], name=k, mode="lines",
                                       line=dict(width=2.2, color=COL.get(k, MUTED), dash=DASH.get(k, "solid"))))
            f.frames = [go.Frame(data=[go.Scatter(x=Y.index[:e], y=Y[k].iloc[:e]) for k in sel], name=str(e),
                                 layout=go.Layout(title=dict(text=f"{Y.index[e - 1]:%d %b %Y}", x=0.01, font=dict(size=13, color=INK2))))
                        for e in ends]
            lo_, hi_ = float(np.nanmin(Y.values)), float(np.nanmax(Y.values)); pad = (hi_ - lo_) * 0.06 or 0.01
            f.update_layout(xaxis=dict(range=[Y.index[0], Y.index[-1]]), yaxis=dict(range=[lo_ - pad, hi_ + pad]),
                            legend=dict(orientation="h", y=-0.12), margin=dict(t=40, b=60),
                            updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.22, xanchor="left", showactive=False,
                                              buttons=[dict(label="▶ Play", method="animate",
                                                            args=[None, dict(frame=dict(duration=60, redraw=False), fromcurrent=True,
                                                                             transition=dict(duration=0))]),
                                                       dict(label="❚❚ Pause", method="animate",
                                                            args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
            st.plotly_chart(f, width="stretch")
    with r:
        st.markdown("##### Leaderboard · return in period")
        lb_ = sorted([(k, P[k]["Return"]) for k in sel], key=lambda x: x[1])
        f = base_fig(450, None, ".0%")
        f.add_trace(go.Bar(y=[k for k, _ in lb_], x=[v for _, v in lb_], orientation="h",
                           marker=dict(color=[COL.get(k, MUTED) for k, _ in lb_], cornerradius=4),
                           text=[spct(v) for _, v in lb_], textposition="outside", cliponaxis=False,
                           customdata=[[usd(P[k]["Final value"]), pct(P[k]["Max drawdown"]), num(P[k]["Sharpe"])] for k, _ in lb_],
                           hovertemplate="<b>%{y}</b><br>return %{x:+.1%}<br>final %{customdata[0]}<br>max DD %{customdata[1]}"
                                         "<br>Sharpe %{customdata[2]}<extra></extra>"))
        f.update_layout(showlegend=False, hovermode="closest", margin=dict(l=10, r=40, t=30, b=10),
                        xaxis=dict(tickformat=".0%", showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor=MUTED),
                        yaxis=dict(gridcolor=PANEL))
        st.plotly_chart(f, width="stretch")

    l, r = st.columns([2.2, 1])
    with l:
        st.markdown("##### Drawdown from peak")
        f = base_fig(300, None, ".0%")
        dd_items = []
        for k in sel:
            sr = E[k].dropna(); dd = sr / sr.cummax() - 1
            f.add_trace(go.Scatter(x=dd.index, y=dd, name=k, line=dict(width=1.6, color=COL.get(k, MUTED), dash=DASH.get(k, "solid")),
                                   fill="tozeroy" if k == HEAD else None, hovertemplate="%{y:.1%}"))
            dd_items.append((f"{k} · worst {pct(dd.min())}", dd.index[-1], float(dd.iloc[-1]), COL.get(k, MUTED)))
        end_labels(f, dd_items, lambda v: "", gap_frac=0.11, rmargin=250)
        f.update_layout(showlegend=False)
        st.plotly_chart(f, width="stretch")
    with r:
        st.markdown("##### Market exposure · share of equity in COST")
        f = base_fig(300, None, ".0%")
        for k in [k for k in sel if k in POS]:
            f.add_trace(go.Scatter(x=POS.index, y=POS[k], name=k, line=dict(width=1.6, shape="hv", color=COL.get(k, MUTED),
                                   dash=DASH.get(k, "solid")), hovertemplate="%{y:.0%}"))
        f.update_layout(yaxis=dict(range=[-0.05, 1.08]), legend=dict(font=dict(size=10), y=1.2))
        st.plotly_chart(f, width="stretch")

    st.markdown("##### Key findings")
    if W == "review" and not sub:
        sh_ = S["trackA"]["portfolio"]["shuffled_FULL"]
        st.markdown(f"""<div class="card note">
        <b>0. Main strategy — Track C (LSTM + 4 agents): {usd(tc['Final value'])} ({spct(tc['Return'])}).</b> It bought at the
        2 Oct open and held, so it equals buy &amp; hold ({usd(bh['Final value'])}). Track C was made the main strategy on 1 Dec 2026,
        <b>after</b> these results were known (post-hoc); the pre-registered v2 selection was buy &amp; hold, whose ledger is archived in
        <code>ledger_archive/v2_buyhold/</code>. Its forecasts showed no skill in the long tests (direction accuracy here
        {pct(C_ACC)} vs {pct(C_UP)} "always up").<br>
        <b>1. Track A stayed in cash.</b> From a cold USD 1M cash start the MLP ranked HOLD most likely on every one of the
        {len(pA)} sessions (P(BUY) never above {pct(pA.p_buy.max(), 0)}), so the judge opened no position: final value
        {usd(ta['Final value'])} ({spct(ta['Return'])}), no costs, no drawdown.<br>
        <b>2. COST rallied strongly</b> ({spct(bh['Return'])} buy-and-hold, worst dip {pct(bh['Max drawdown'])}); Track B, long on
        {int((pB.p_up > 0.5).sum())} of {len(pB)} days, made {spct(tb['Return'])} after costs; 5-day momentum {spct(P['5-day momentum']['Return'])}.<br>
        <b>3. Accuracy.</b> Track A {pct(A_['Accuracy'])} vs {pct(A_['Baseline accuracy (majority class)'])} majority class;
        Track B {pct(B_['Accuracy'])} vs {pct(B_['Baseline accuracy (always up)'])} "always up" — only ~35 decisions, so very noisy.<br>
        <b>4. Luck test:</b> all 200 date-shuffled versions of Track A's signals also stayed flat
        ({pct(sh_.get('share_real_ties', np.nan), 0)} ties), because no single day had a strong BUY vote.<br>
        <b>5. Protocol.</b> Settings frozen (chosen on 2012–2015); both models refit once on outcomes before 1 Oct 2026;
        test run once (<code>frozen/OCTNOV_LOCK.json</code>, data end {S.get('locked_data_end', S['data_end'])}). Sessions after that
        are added from the newest forward update (same frozen models, checked equal to the locked run on common dates), now to the
        close of {S['data_end']}.
        </div>""", unsafe_allow_html=True)
    else:
        best = max(P, key=lambda k: P[k]["Return"] if pd.notna(P[k]["Return"]) else -9)
        st.markdown(f"""<div class="card note">
        <b>1. Best return in this period: {best}</b> ({spct(P[best]['Return'])}). Buy &amp; hold {spct(bh['Return'])},
        Track A {spct(ta['Return'])}, Track B {spct(tb['Return'])}.<br>
        <b>2. Risk control, not prediction.</b> Track A held COST on average {pct(POS['Track A'].mean(), 0)} of the time and its worst
        drawdown was {pct(ta['Max drawdown'])} vs {pct(bh['Max drawdown'])} for buy-and-hold.<br>
        <b>3. Forecasting skill is weak.</b> Track A accuracy {pct(A_['Accuracy'])} vs {pct(A_['Baseline accuracy (majority class)'])}
        majority class; Track B {pct(B_['Accuracy'])} vs {pct(B_['Baseline accuracy (always up)'])} "always up".<br>
        <b>4. Track C (main strategy since 1 Dec 2026, chosen post-hoc):</b> {spct(tc['Return'])}, max drawdown
        {pct(tc['Max drawdown'])}; direction accuracy {pct(C_ACC)} vs {pct(C_UP)} "always up" → no forecasting skill.
        The pre-registered v2 selection chose buy-and-hold.
        </div>""", unsafe_allow_html=True)

# ============================================================================ 1b. STRATEGY ARENA
COL["Track C"] = "#7a52c7"
FAMILY_COL = {"Main strategy": COL["Track C"], "Benchmark (v2)": COL["Buy & Hold"], "Model track": COL["Track A"],
              "Baseline": COL["Donchian 20/10"], "Rule (Strategies.jpeg)": MUTED}


@st.cache_data(show_spinner=False)
def load_arena(mtimes):
    """Newest forward update: every strategy on the review window (USD 1M cash on 1 Oct 2026)."""
    files = sorted(RES.glob("forward_*_summary.json"))
    files = [f for f in files if "review_window_all_strategies" in _j(f)]
    if not files:
        return None, None, None
    fs = _j(files[-1]); base = str(files[-1]).replace("_summary.json", "")
    eq = pd.read_csv(base + "_review_equity.csv", index_col=0, parse_dates=True)
    ps = pd.read_csv(base + "_review_positions.csv", index_col=0, parse_dates=True)
    return fs, eq, ps


@st.cache_data(show_spinner=False)
def load_trackc_rules(mtimes):
    out = {}
    if (RES / "C_summary.json").exists():
        out["C"] = _j(RES / "C_summary.json"); out["C_cfg"] = _j(FROZEN / "config_C.json")
        out["C_eq"] = pd.read_csv(RES / "C_holdout_equity.csv", index_col=0, parse_dates=True)
    if (RES / "rules_test_results.csv").exists():
        out["R_cfg"] = _j(FROZEN / "config_rules.json")
        out["R_test"] = pd.read_csv(RES / "rules_test_results.csv", index_col=[0, 1])
    return out


def family(k):
    if k == MAIN_KEY: return "Main strategy"
    if k.startswith("v2"): return "Benchmark (v2)"
    if k.startswith("Track"): return "Model track"
    if k.startswith("rule"): return "Rule (Strategies.jpeg)"
    return "Baseline"


def arena_colour(k):
    for key in ("Track A", "Track B", "Track C", "Donchian 20/10", "SMA50 vol-target", "5-day momentum"):
        if k.startswith(key): return COL[key]
    return COL["Buy & Hold"] if k.startswith("v2") else MUTED


def _arena():
    fs, EQ, PS = load_arena(tuple(p.stat().st_mtime for p in RES.glob("forward_*")))
    TR = load_trackc_rules(tuple(p.stat().st_mtime for p in list(RES.glob("C_*")) + list(RES.glob("rules_*"))))
    if fs is None:
        st.warning("No forward update with the all-strategy review window yet — run `cost_project/cost_forward.py`.")
    else:
        ck = fs["review_window_checks"]
        okall = ck["rules_equal_locked_on_common_dates"] and ck["trackC_equal_locked_on_common_dates"] and ck["headline_equal_locked_on_common_dates"]
        st.markdown(
            f'<span class="pill info">Review window · USD 1M cash on 1 Oct 2026 → close of {fs["data_end"]}</span>'
            f'<span class="pill {"ok" if okall else "bad"}">{"identical to the locked review run on every common date" if okall else "MISMATCH with the locked run"}</span>'
            f'<span class="pill {"warn" if fs["data_report"].get("provisional") else "ok"}">'
            f'{"latest bar provisional" if fs["data_report"].get("provisional") else "latest bar final"}</span>'
            f'<span class="pill">{len(fs["review_window_all_strategies"])} strategies · frozen settings · nothing tuned on this window</span>',
            unsafe_allow_html=True)
        T = pd.DataFrame(fs["review_window_all_strategies"]).T
        T["family"] = [family(k) for k in T.index]
        T = T.astype({"final_usd": float, "return_%": float, "max_dd_%": float, "trades": int, "costs_usd": float, "next_open_weight": float})
        head_ret = float(T.loc[MAIN_KEY, "return_%"])

        c1, c2 = st.columns([3, 2])
        with c1:
            fams = st.pills("Families", list(FAMILY_COL), selection_mode="multi", default=list(FAMILY_COL), key="arena_fam")
        with c2:
            sort_by = st.segmented_control("Rank by", ["Return", "Max drawdown", "Transactions"], default="Return", key="arena_sort") or "Return"
        Tv = T[T.family.isin(fams or list(FAMILY_COL))]
        key = {"Return": ("return_%", False), "Max drawdown": ("max_dd_%", False), "Transactions": ("trades", True)}[sort_by]
        Tv = Tv.sort_values([key[0], "return_%"], ascending=[key[1], False])

        others = T.drop(MAIN_KEY)
        best = others["return_%"].idxmax()
        k = st.columns(5)
        kpi(k[0], "Main · Track C (LSTM)", usd(T.loc[MAIN_KEY, "final_usd"] * SCALE), f"{head_ret:+.2f}% since 1 Oct", COL["Track C"])
        tie = abs(others.loc[best, "return_%"] - head_ret) < 1e-9
        kpi(k[1], "Best other strategy", f"{others.loc[best, 'return_%']:+.2f}%",
            best.replace("rule · ", "") + (" · tied with Track C" if tie else ""), arena_colour(best))
        kpi(k[2], "Beat Track C", f"{int((others['return_%'] > head_ret + 1e-9).sum())} / {len(others)}",
            f"{int((abs(others['return_%'] - head_ret) < 1e-9).sum())} tied with it", ACCENT)
        kpi(k[3], "Never traded", f"{int((T.trades == 0).sum())}", "no entry signal in the window", MUTED)
        kpi(k[4], "Lost money", f"{int((T['return_%'] < 0).sum())}", "net of costs", "#c0392b")
        st.write("")

        tab_df = pd.DataFrame({
            "strategy": [s.replace("rule · ", "") for s in Tv.index], "family": Tv.family.values,
            "final value": Tv.final_usd.values * SCALE, "net profit": (Tv.final_usd.values - START_USD) * SCALE,
            "return": Tv["return_%"].values / 100, "vs Track C (pp)": Tv["return_%"].values - head_ret,
            "max DD": Tv["max_dd_%"].values / 100, "transactions": Tv.trades.values, "costs": Tv.costs_usd.values * SCALE,
            "next open": ["cash" if w == 0 else f"long {100 * w:.0f}%" for w in Tv.next_open_weight.values]})
        rmin, rmax = float(T["return_%"].min()) / 100, float(T["return_%"].max()) / 100
        st.dataframe(tab_df, width="stretch", hide_index=True, height=min(38 * (len(tab_df) + 1), 820), column_config={
            "final value": st.column_config.NumberColumn(format="$%,.0f"),
            "net profit": st.column_config.NumberColumn(format="$%+,.0f"),
            "return": st.column_config.ProgressColumn(format="percent", min_value=min(rmin, 0.0), max_value=max(rmax, 0.01)),
            "vs Track C (pp)": st.column_config.NumberColumn(format="%+.2f"),
            "max DD": st.column_config.NumberColumn(format="percent"),
            "costs": st.column_config.NumberColumn(format="$%,.0f")})

        st.markdown("##### Portfolio paths")
        rules_sorted = T[T.family == "Rule (Strategies.jpeg)"]["return_%"].sort_values()
        default = [MAIN_KEY, "v2 Buy & Hold (headline)", "Track A · agents + judge", "Track B · vol-targeted",
                   rules_sorted.index[-1], rules_sorted.index[0]]
        pick = st.multiselect("Strategies to plot", list(T.index), default=[x for x in default if x in T.index],
                              format_func=lambda s: s.replace("rule · ", "rule: "), key="arena_pick")
        f = base_fig(430, None, YFMT[0]); items = []
        dashes = ["solid", "dot", "dash", "longdash", "dashdot"]
        for i, s in enumerate(pick):
            y = series_y(EQ[s] * SCALE); colr = arena_colour(s)
            dash = dashes[i % len(dashes)] if family(s) == "Rule (Strategies.jpeg)" else ("dash" if s.startswith("5-day") else "solid")
            f.add_trace(go.Scatter(x=y.index, y=y, name=s.replace("rule · ", ""), line=dict(color=colr, width=2.6 if s == MAIN_KEY else 1.8, dash=dash),
                                   hovertemplate="%{y:" + ("$,.0f" if units_mode == "Value ($)" else ".2%") + "}"))
            items.append((s.replace("rule · ", "").replace(" (headline)", " (benchmark)"), y.index[-1], float(y.iloc[-1]), colr))
        f.update_layout(showlegend=False)
        st.plotly_chart(end_labels(f, items, YFMT[1], rmargin=260), width="stretch")

        st.markdown("##### When each strategy was invested (decision at the close → position from the next open)")
        order = T.sort_values("return_%").index
        Z = (PS.reindex(columns=order).T.fillna(0) > 0).astype(int)   # a strategy without a position record never traded
        hm = go.Figure(go.Heatmap(z=Z.values, x=Z.columns, y=[s.replace("rule · ", "") for s in order], colorscale=[[0, "#f1f0ec"], [1, COL["Track B"]]],
                                  showscale=False, xgap=1, ygap=2, hovertemplate="%{y}<br>%{x|%d %b}: %{z}<extra>1 = long, 0 = cash</extra>"))
        hm.update_layout(height=28 * len(order) + 60, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                         font=dict(color=INK2, size=11), xaxis=dict(showgrid=False), yaxis=dict(showgrid=False))
        st.plotly_chart(hm, width="stretch")

        st.markdown(f"""<div class="card note"><b>Reading.</b> Track C (the main strategy since 1 Dec, chosen post-hoc) bought at the
        2 Oct open and held, so it ties buy &amp; hold (the pre-registered v2 selection) and ATR breakout; nothing beat them. Trend rules entered
        between 7 and 26 Oct and missed the rise before their signal. Mean-reversion rules waited for a dip that never came and
        stayed in cash. Each strategy keeps the settings frozen before the window (rules: 2000–2015; models: refit on outcomes
        before 1 Oct). Run <code>cost_project/cost_forward.py</code> after each US close to add sessions up to 30 Nov.</div>""",
                    unsafe_allow_html=True)

    st.markdown("---")
    if "C" in TR:
        with st.expander("🧠 Track C — LSTM/GRU return forecaster with four agents (course methodology)", expanded=False):
            cc_, CS = TR["C_cfg"], TR["C"]
            st.markdown(f'<span class="pill info">selected on 2012–15: {cc_["cell"]} · {cc_["units"]} units · lookback {cc_["lookback"]} · '
                        f'τ = {100 * cc_["tau"]:.2f}%</span><span class="pill warn">designed after the final test was opened; made the main strategy on 1 Dec 2026 (post-hoc)</span>',
                        unsafe_allow_html=True)
            fm = pd.DataFrame({lab: CS[w]["forecast"] for w, lab in (("confirm", "2016–20"), ("holdout", "2021–26"), ("octnov", "Oct–Nov 2026"))}).T
            st.dataframe(pd.DataFrame({"MAE %": fm["MAE_%"], "MAE zero forecast %": fm["MAE_zero_%"], "RMSE %": fm["RMSE_%"],
                                       "RMSE zero forecast %": fm["RMSE_zero_%"], "direction acc. %": fm["directional_acc_%"],
                                       "always-up %": fm["always_up_acc_%"], "rank corr.": fm["IC_spearman"]}).round(4), width="stretch")
            l, r = st.columns([3, 2])
            with l:
                ce = TR["C_eq"] * SCALE; f = base_fig(320, None, "$,.3s"); its = []
                for k_, colr in (("Buy&Hold", COL["Buy & Hold"]), ("Track C", COL["Track C"])):
                    f.add_trace(go.Scatter(x=ce.index, y=ce[k_], name=k_, line=dict(color=colr, width=1.8), hovertemplate="%{y:$,.0f}"))
                    its.append((k_, ce.index[-1], float(ce[k_].iloc[-1]), colr))
                f.update_layout(showlegend=False, title=dict(text="Final test 2021 → 2026: Track C vs buy & hold", font=dict(size=13)))
                st.plotly_chart(end_labels(f, its, lambda v: usd(v)), width="stretch")
            with r:
                st.markdown("""<div class="card note"><b>The four agents</b><br>
                1 · <b>Forecast</b>: 5-seed ensemble → expected next open-to-open return, its spread, sign agreement<br>
                2 · <b>Strategy</b>: long if forecast &gt; τ, exit if &lt; −τ, else keep<br>
                3 · <b>Risk</b>: size min(1, 0.40/rv20), no leverage; entry blocked if &lt; 60% of seeds agree; portfolio −20% from peak → cash for 20 sessions<br>
                4 · <b>Execution</b>: next open, 0.10% fee + 0.05% slippage, one event record per session</div>""", unsafe_allow_html=True)
                ph = CS["holdout"]["portfolio"]
                st.markdown(f'<div class="card note">Final test: <b>{ph["return_%"]:+.1f}%</b> · Sharpe {ph["sharpe_ann252"]:.2f} · '
                            f'max DD {ph["max_dd_%"]:.1f}% · {ph["trades"]} transactions. RMSE {CS["holdout"]["forecast"]["RMSE_%"]:.4f}% vs '
                            f'{CS["holdout"]["forecast"]["RMSE_zero_%"]:.4f}% for a zero forecast → no forecasting skill.</div>', unsafe_allow_html=True)
    if "R_cfg" in TR:
        with st.expander("📐 The 17 rule strategies on the long history (selection 2000–15, qualification 2016–20, final test 2021–26)", expanded=False):
            rc = TR["R_cfg"]; rt = TR["R_test"].loc["holdout"]
            bhc = rc["buy_hold"]["confirm"]
            rows = []
            for k_, v in rc["strategies"].items():
                rows.append({"strategy": k_, "parameters": ", ".join(f"{a}={b}" for a, b in v["params"].items()),
                             "2016–20 return": v["confirm"]["return_%"] / 100, "2016–20 Sharpe": v["confirm"]["sharpe_ann252"],
                             "qualified": "yes" if v["qualified"] else "no",
                             "2021–26 return": float(rt.loc[k_, "return_%"]) / 100, "2021–26 Sharpe": float(rt.loc[k_, "sharpe_ann252"]),
                             "2021–26 max DD": float(rt.loc[k_, "max_dd_%"]) / 100})
            st.markdown(f'<span class="pill">buy &amp; hold 2016–20: {bhc["return_%"]:+.1f}%, Sharpe {bhc["sharpe_ann252"]:.2f}</span>'
                        f'<span class="pill">buy &amp; hold 2021–26: {float(rt.loc["Buy & Hold", "return_%"]):+.1f}%, Sharpe {float(rt.loc["Buy & Hold", "sharpe_ann252"]):.2f}</span>'
                        f'<span class="pill warn">qualified: {sum(v["qualified"] for v in rc["strategies"].values())} of 17</span>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(rows).sort_values("2021–26 return", ascending=False), width="stretch", hide_index=True, column_config={
                "2016–20 return": st.column_config.NumberColumn(format="percent"), "2021–26 return": st.column_config.NumberColumn(format="percent"),
                "2021–26 max DD": st.column_config.NumberColumn(format="percent"),
                "2016–20 Sharpe": st.column_config.NumberColumn(format="%.2f"), "2021–26 Sharpe": st.column_config.NumberColumn(format="%.2f")})
            st.caption("A strategy that looks good only on 2021–26 is not adopted: that would be choosing on the test. "
                       "The picture's Sharpe ratios come from other tickers and do not transfer to COST.")


with tabs[1]:
    _arena()


# ============================================================================== 2. STRATEGY GUIDE
GUIDE = {
    "Track C": dict(
        role=("Main strategy · LSTM forecaster + 4 agents (since 1 Dec 2026, post-hoc)", "ok"),
        one="An LSTM network forecasts the next open-to-open return; four agents turn the forecast into a position: "
            "forecast → strategy → risk → execution.",
        steps=["Forecast agent: 5 LSTM seeds read the last 20 sessions of 22 features at the close of day t → expected return μ, "
               "spread, share of seeds that say 'up'.",
               "Strategy agent: LONG if μ > 0.05%, EXIT if μ < −0.05%, otherwise keep the current state.",
               "Risk agent: long only, size min(1, 40% / 20-day volatility); a new entry needs ≥ 60% of seeds up; "
               "−20% from the peak → cash for 20 sessions.",
               "Execution agent: fill at the next open with 0.10% fee + 0.05% slippage; rebalance only on an in/out change "
               "or a weight change above 10 points."],
        params={"Network": "LSTM, 32 units, lookback 20, dropout 0.2, Dense 16", "Seeds": "5 (ensemble)", "τ": "0.05%",
                "Selected on": "validation 2012–2015 (frozen/config_C.json)",
                "Refit": "once, outcomes before 1 Oct 2026 (weights frozen in frozen/forward_refit_2026-10-01)",
                "Made main strategy": "1 Dec 2026, after the results were known (AUDIT_NOTES §7)"},
        why="It is the deep-learning model of the course brief and now drives the decision ledger. In the long tests its "
            "forecasts were no better than a zero forecast, and buy & hold remains the bar to beat."),
    "Buy & Hold": dict(
        role=("Benchmark · pre-registered v2 selection (ledger archived)", "info"),
        one="Buy COST with all the capital at the first open of the window, then hold to the end. No model, no timing.",
        steps=["Decision at the close of the first session: target weight = 100%.",
               "Fill at the next open with 0.10% fee + 0.05% slippage.",
               "Hold every later day (no rebalancing, no stop)."],
        params={"Target weight": "1.0 (always fully invested)", "Selected by": "frozen/config_v2.json (2012–2020)",
                "Selection rule": cfg["v2"]["rule"], "Why chosen": "none of V1–V5 qualified"},
        why="It is the benchmark every active strategy must beat. It was the pre-registered v2 choice and was the ledger's "
            "strategy until 1 Dec 2026; that chain is archived unchanged in ledger_archive/v2_buyhold/."),
    "Track A": dict(
        role=("Research model · MLP + agents + judge", "info"),
        one="A neural network predicts tomorrow's move as SELL / HOLD / BUY; three agents argue a case and a judge decides, "
            "with ATR-based risk sizing and a stop.",
        steps=[f"Build {N_FEAT_A} features at the close of day t (price/volume, mean reversion, AMD, ICT structure).",
               f"Stack the last {cfg['A']['lookback']} days → {cfg['A']['lookback'] * N_FEAT_A:,} inputs, robust-scaled on training rows.",
               "5-seed MLP ensemble outputs P(SELL), P(HOLD), P(BUY).",
               "BUY, SELL and HOLD agents score their case (network probability + structure + RSI + volatility).",
               f"Judge: HOLD if max probability < {q.MIN_TOP_PROB:.0%}; BUY needs P(BUY) ≥ {q.PROB_ACT:.0%} or AMD/ICT support and no "
               "extreme volatility; SELL symmetric.",
               "Fill at the next open; risk 2% of equity per trade; stop = clip(2·ATR%, 3%, 20%)."],
        params={"Lookback": cfg["A"]["lookback"], "Dropout": cfg["A"]["dropout"], "L2": cfg["A"]["l2"],
                "Learning rate": cfg["A"]["lr"], "Ensemble": "5 seeds (42–46)",
                "Validation balanced acc.": pct(cfg["A"]["val_balanced_acc"]), "Selection": cfg["A"]["selection"]},
        why="Tests whether price structure + a neural forecaster add value beyond buy-and-hold. Out of sample its value was "
            "lower drawdown, not higher return; from a cold cash start it can stay flat (review test)."),
    "Track B": dict(
        role=("Second model · gradient boosting, up/down", "info"),
        one="A shallow gradient-boosting classifier predicts whether the next open-to-open return is positive; when it is "
            "> 50% likely, hold COST with a volatility-targeted weight.",
        steps=["19 trend / volatility / market-context features at the close of day t.",
               f"HistGradientBoosting (depth {cfg['B']['param']}, 200 iterations, learning rate 0.05, L2 1.0, balanced classes).",
               "Long if P(up) > 50%, target weight = min(1, 40% / realised 20-day volatility); otherwise cash.",
               "Rebalance only if the target moves by more than 10 points; fill at the next open with costs."],
        params={"Model": f"{cfg['B']['model']} depth {cfg['B']['param']}", "Horizon H": cfg["B"]["H"],
                "Validation balanced acc.": pct(cfg["B"]["val_balanced_acc"]), "Validation accuracy": pct(cfg["B"]["val_accuracy"]),
                "Vol target / band": "40% / 10 pts", "Selection": cfg["B"]["selection"]},
        why="A simpler, well-regularised model on a cleaner binary target, to check whether Track A's difficulty comes "
            "from the 3-class target or from the asset itself."),
    "5-day momentum": dict(
        role=("Naive comparison · added after the review window was seen", "warn"),
        one="Hold COST if today's close is above the close 5 trading sessions ago; otherwise stay in cash.",
        steps=["Signal at the close of day t: 1[C(t) > C(t−5)].", "Fill at the next open, same simulator and costs as Track B.",
               "No fitted parameter."],
        params={"Lookback": "5 sessions", "Weight": "1 or 0", "Pre-registered": "No — comparison only"},
        why="A transparent 'does simple trend-following explain the result?' check. It is never used to select anything."),
    "Donchian 20/10": dict(
        role=("Model-free reference rule", "warn"),
        one="Classic channel breakout: buy when the close breaks the prior 20-day high, exit when it breaks the prior 10-day low.",
        steps=["Entry: C(t) > max(High, t−20…t−1).", "Exit: C(t) < min(Low, t−10…t−1).", "Fill at the next open with costs."],
        params={"Entry channel": "20 days", "Exit channel": "10 days", "Weight": "1 or 0"},
        why="Benchmark for 'any trend rule' with zero learning."),
    "SMA50 vol-target": dict(
        role=("Model-free reference rule", "warn"),
        one="Hold COST when the close is above its 50-day average, sized to a 40% volatility target.",
        steps=["Signal: C(t) > SMA50(t).", "Weight = min(1, 40% / realised 20-day vol).", "Same simulator and band as Track B."],
        params={"Trend filter": "SMA 50", "Vol target": "40%", "Band": "10 pts"},
        why="Same sizing as Track B but without a model, isolating what the classifier itself adds."),
}
FEAT_B_DESC = {"sma20_gap": "Close / SMA20 − 1", "sma50_gap": "Close / SMA50 − 1", "sma100_gap": "Close / SMA100 − 1",
               "sma200_gap": "Close / SMA200 − 1", "donch_pos": "Position inside the 20-day high–low channel (0–1)",
               "tsmom30": "30-session return", "tsmom90": "90-session return", "dd90": "Drawdown from the 90-day high",
               "rv20": "Realised 20-day volatility (annualised)", "rv_ratio": "10-day / 60-day volatility",
               "atr_pct": "ATR(14) as % of price", "rsi14": "RSI(14)", "volume_z20": "Volume z-score (20 days)",
               "dist_down": "AMD distribution-down flag", "bos_up": "ICT break of structure up",
               "spx_sma50_gap": "S&P 500 / its SMA50 − 1", "spx_ret5": "S&P 500 5-session return",
               "spx_rv20": "S&P 500 20-day volatility", "rel30_cost_spx": "COST vs S&P 500, 30-session relative return"}

# ================================================================================ 2. MODEL MAP
bbm = pB[pB.y.notna()]
mom_acc_p = float((mom_signal(px_.Close).reindex(bbm.index) == bbm.y).mean()) if len(bbm) else np.nan
fam = searchB.groupby("model").balanced_acc.max()


def node(title, sub, chips=(), colr=None, tag=None):
    ch = "".join(f'<span class="chip{(" " + c_[1]) if isinstance(c_, tuple) and c_[1] else ""}">{c_[0] if isinstance(c_, tuple) else c_}</span>'
                 for c_ in chips)
    tg = f'<span class="pill {tag[1]}" style="font-size:.66rem;float:right">{tag[0]}</span>' if tag else ""
    return (f'<div class="tnode" style="--acc:{colr or GRID}">{tg}<div class="tt">{title}</div><div class="ts">{sub}</div>'
            f'<div class="chips">{ch}</div></div>')


def acc_chip(v, base, lbl="acc."):
    good = pd.notna(v) and pd.notna(base) and v > base
    return (f"{lbl} {pct(v)} vs {pct(base)}", "up" if good else "down")


def ret_chip(k):
    return (f"return {spct(P[k]['Return'])} · DD {pct(P[k]['Max drawdown'])}",
            "up" if P[k]["Return"] >= bh["Return"] - 1e-12 else "down")


def branch(title, sub, nodes):
    return (f'<div class="tbranch"><div class="thead">{title}<div class="ts">{sub}</div></div>'
            f'<div class="tkids">{"".join(nodes)}</div></div>')


with tabs[2]:
    st.markdown(f'<div class="note" style="margin-bottom:.4rem">How the whole project fits together — read top to bottom: '
                f'data feeds the <b>forecasting models</b>, the models feed <b>trading strategies</b>, and every strategy is compared '
                f'with <b>benchmarks</b> on identical dates and costs. Numbers follow the window and period chosen in the sidebar '
                f'({E.index[0]:%d %b %Y} → {E.index[-1]:%d %b %Y}). <span class="chip up">green</span> beats its naive baseline '
                f'(accuracy) or buy &amp; hold (return); <span class="chip down">red</span> does not.</div>', unsafe_allow_html=True)
    root = (f'<div class="troot"><div class="tt">COST prediction bot</div><div class="ts">{wname} · start {usd(invest)} · '
            f'fee 0.10% + slippage 0.05% · fill at next open</div></div>')
    b1_ = branch("① Data &amp; features", "what the models see at the close of day t", [
        node("COST daily prices", f"Yahoo Finance, split/dividend-adjusted · {rep['COST']['rows']:,} sessions "
             f"{rep['COST']['start'][:4]}→{rep['COST']['end'][:4]}", [f"SHA {rep['COST']['sha256'][:10]}…"], ACCENT),
        node("S&amp;P 500 context", "market trend, 5-day return, volatility, relative strength (Track B)", ["4 features"], ACCENT),
        node(f"Track A inputs · {N_FEAT_A} features", f"{len(q.BASE)} price/volume &amp; mean reversion · {len(q.AMD)} AMD · "
             f"{len(q.ICT)} ICT × {cfg['A']['lookback']}-day window", [f"{cfg['A']['lookback'] * N_FEAT_A:,} inputs"], COL["Track A"]),
        node("Track B inputs · 19 features", "SMA gaps, Donchian position, momentum, drawdown, volatility, RSI, volume, S&amp;P",
             ["one row per day"], COL["Track B"])])
    b2_ = branch("② Forecasting models", "predict tomorrow · accuracy vs naive baseline", [
        node("Track A · MLP ensemble", f"3-class SELL / HOLD / BUY · 5 seeds · Dense 64→32→3 · dropout {cfg['A']['dropout']}",
             [acc_chip(A_["Accuracy"], A_["Baseline accuracy (majority class)"]),
              acc_chip(A_["Balanced accuracy"], 1 / 3, "balanced"), f"validation balanced {pct(cfg['A']['val_balanced_acc'])}"],
             COL["Track A"], ("chosen", "info")),
        node("Track B · gradient boosting", f"up / down, next open → open · depth {cfg['B']['param']}, 200 iterations",
             [acc_chip(B_["Accuracy"], B_["Baseline accuracy (always up)"]), acc_chip(B_["Balanced accuracy"], 0.5, "balanced"),
              f"validation balanced {pct(cfg['B']['val_balanced_acc'])}"], COL["Track B"], ("chosen", "info")),
        node("Logistic regression", "Track B candidate (C 0.01 / 0.1 / 1)", [f"validation balanced {pct(fam.get('LR'))}"], MUTED,
             ("rejected", "warn")),
        node("Random forest", "Track B candidate (leaf 20 / 50, 300 trees)", [f"validation balanced {pct(fam.get('RF'))}"], MUTED,
             ("rejected", "warn")),
        node("Crash-risk classifiers", "P(20-day return &lt; −5%) · boosting (V4) and logistic (V5), inputs of the v2 overlays",
             ["judged on 2012–2020"], MUTED, ("v2", "warn"))])
    b3_ = branch("③ Trading strategies", "turn forecasts into positions", [
        node("Track C · LSTM + 4 agents · MAIN", "forecast → strategy → risk → execution agents · vol-targeted long",
             [ret_chip("Track C"), f"direction {pct(C_ACC)} vs up {pct(C_UP)}"], COL["Track C"], ("main · post-hoc", "ok")),
        node("Track A · agents + judge", "uses the MLP · agents add AMD, ICT, RSI, volatility · 2% risk, ATR stop",
             [ret_chip("Track A"), f"exposure {pct(POS['Track A'].mean(), 0)}"], COL["Track A"], ("research", "info")),
        node("↳ NN only (ablation)", "network argmax alone, no agents", [ret_chip("Track A (NN only)")], COL["Track A (NN only)"]),
        node("↳ AMD only (ablation)", "structure signal alone, no network", [ret_chip("Track A (AMD only)")], COL["Track A (AMD only)"]),
        node("Track B · vol-targeted long", "uses boosting · long if P(up) &gt; 50%, weight min(1, 40% / vol20)",
             [ret_chip("Track B"), f"exposure {pct(POS['Track B'].mean(), 0)}"], COL["Track B"], ("second", "info")),
        node("v2 designs V1–V5", "SMA200 filters, 25% vol target, crash-risk overlays · low turnover",
             ["none qualified on 2012–2020", "→ Buy &amp; Hold selected"], MUTED, ("pre-registered", "ok"))])
    b4_ = branch("④ Benchmarks &amp; selection", "the bar every strategy must clear", [
        node("Buy &amp; Hold · BENCHMARK", "pre-registered v2 selection · buy on day 1, then hold", [ret_chip("Buy & Hold"), "1 trade"],
             COL["Buy & Hold"], ("pre-registered", "info")),
        node("5-day momentum", "long if C(t) &gt; C(t−5) · leakage-audited",
             [acc_chip(mom_acc_p, B_["Baseline accuracy (always up)"]), ret_chip("5-day momentum")], COL["5-day momentum"],
             ("post-hoc", "warn")),
        node("Donchian 20/10", "buy a 20-day-high breakout, exit at the 10-day low", [ret_chip("Donchian 20/10")],
             COL["Donchian 20/10"], ("rule", "warn")),
        node("SMA50 vol-target", "above SMA50 with Track B's sizing, no model", [ret_chip("SMA50 vol-target")],
             COL["SMA50 vol-target"], ("rule", "warn")),
        node("Naive forecasts", "majority class (A) · always up (B) · chance 33.3% / 50%",
             [f"majority {pct(A_['Baseline accuracy (majority class)'])}", f"always up {pct(B_['Baseline accuracy (always up)'])}"], MUTED)])
    st.markdown(f'<div class="tree">{root}<div class="tstem"></div><div class="tbranches">{b1_}{b2_}{b3_}{b4_}</div></div>',
                unsafe_allow_html=True)

    st.markdown("##### Comparison of every model and strategy")
    MM = [("Track C · LSTM ensemble", "Forecasting model", "LSTM 32 units, 5 seeds", "next-day return (direction scored)", "—",
           C_ACC, np.nan, C_UP, "Track C"),
          ("Track C strategy (MAIN)", "Strategy · main since 1 Dec (post-hoc)", "LSTM + 4 agents", "weight 0–100%", "Track C LSTM",
           np.nan, np.nan, np.nan, "Track C"),
          ("Track A · MLP ensemble", "Forecasting model", "Neural network, 5 seeds", "SELL/HOLD/BUY next day", "—",
           A_["Accuracy"], A_["Balanced accuracy"], A_["Baseline accuracy (majority class)"], "Track A"),
          ("Track B · gradient boosting", "Forecasting model", "HistGradientBoosting depth 2", "up/down next open→open", "—",
           B_["Accuracy"], B_["Balanced accuracy"], B_["Baseline accuracy (always up)"], "Track B"),
          ("Track A strategy", "Strategy", "MLP + 3 agents + judge", "position 0–100%, ATR stop", "Track A MLP",
           np.nan, np.nan, np.nan, "Track A"),
          ("Track A NN only", "Strategy (ablation)", "MLP argmax", "position 0/100%", "Track A MLP", np.nan, np.nan, np.nan,
           "Track A (NN only)"),
          ("Track A AMD only", "Strategy (ablation)", "AMD structure rule", "position 0/100%", "—", np.nan, np.nan, np.nan,
           "Track A (AMD only)"),
          ("Track B strategy", "Strategy", "P(up) > 50%, vol-targeted", "weight 0–100%", "Track B model", np.nan, np.nan, np.nan, "Track B"),
          ("Buy & Hold (v2, pre-registered)", "Benchmark", "always invested", "weight 100%", "—", np.nan, np.nan, np.nan, "Buy & Hold"),
          ("5-day momentum", "Benchmark (post-hoc)", "1[C(t) > C(t−5)]", "weight 0/100%", "—", mom_acc_p, np.nan,
           B_["Baseline accuracy (always up)"], "5-day momentum"),
          ("Donchian 20/10", "Benchmark rule", "channel breakout", "weight 0/100%", "—", np.nan, np.nan, np.nan, "Donchian 20/10"),
          ("SMA50 vol-target", "Benchmark rule", "trend filter + vol sizing", "weight 0–100%", "—", np.nan, np.nan, np.nan, "SMA50 vol-target")]
    CT = pd.DataFrame([{"Name": n, "Layer": la, "Method": me, "Output": ou, "Uses": us,
                        "Accuracy %": 100 * ac if pd.notna(ac) else None, "Balanced acc. %": 100 * ba if pd.notna(ba) else None,
                        "Baseline %": 100 * bl if pd.notna(bl) else None,
                        "Beats baseline": ("✔" if ac > bl else "✘") if pd.notna(ac) and pd.notna(bl) else "",
                        "Return %": 100 * P[k]["Return"], "Max DD %": 100 * P[k]["Max drawdown"], "Sharpe": P[k]["Sharpe"]}
                       for n, la, me, ou, us, ac, ba, bl, k in MM])
    st.dataframe(CT, width="stretch", hide_index=True, column_config={
        "Accuracy %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        "Balanced acc. %": st.column_config.NumberColumn(format="%.1f%%"), "Baseline %": st.column_config.NumberColumn(format="%.1f%%"),
        "Return %": st.column_config.NumberColumn(format="%+.1f%%"), "Max DD %": st.column_config.NumberColumn(format="%.1f%%"),
        "Sharpe": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Accuracy is shown only where an explicit forecast exists. A model's row shows the return of the strategy that uses it. "
               "A model can beat its baseline on accuracy and still lose to buy & hold on return.")

    l, r = st.columns(2)
    with l:
        st.markdown("##### Accuracy vs its naive baseline (black tick)")
        AC = [("Track A MLP", A_["Accuracy"], A_["Baseline accuracy (majority class)"], COL["Track A"]),
              ("Track B boosting", B_["Accuracy"], B_["Baseline accuracy (always up)"], COL["Track B"]),
              ("5-day momentum", mom_acc_p, B_["Baseline accuracy (always up)"], COL["5-day momentum"])]
        f = base_fig(300, None, ".0%")
        f.add_trace(go.Bar(y=[a[0] for a in AC], x=[a[1] for a in AC], orientation="h", name="accuracy",
                           marker=dict(color=[a[3] for a in AC], cornerradius=3), text=[pct(a[1]) for a in AC], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        f.add_trace(go.Scatter(y=[a[0] for a in AC], x=[a[2] for a in AC], mode="markers", name="naive baseline",
                               marker=dict(symbol="line-ns", size=26, line=dict(width=3, color=INK)),
                               hovertemplate="baseline %{x:.1%}<extra></extra>"))
        f.update_layout(hovermode="closest", xaxis=dict(tickformat=".0%", range=[0, 0.85], showgrid=True, gridcolor=GRID),
                        yaxis=dict(autorange="reversed", gridcolor=PANEL), legend=dict(y=1.15))
        st.plotly_chart(f, width="stretch")
    with r:
        st.markdown("##### Validation results that chose the models (2012–2015)")
        VA = [("Track A MLP (chosen)", cfg["A"]["val_balanced_acc"], COL["Track A"]),
              ("Track B boosting (chosen)", fam.get("HGB"), COL["Track B"]),
              ("Logistic regression", fam.get("LR"), MUTED), ("Random forest", fam.get("RF"), MUTED)]
        f = base_fig(300, None, ".0%")
        f.add_trace(go.Bar(y=[v[0] for v in VA], x=[v[1] for v in VA], orientation="h",
                           marker=dict(color=[v[2] for v in VA], cornerradius=3), text=[pct(v[1]) for v in VA],
                           textposition="outside", cliponaxis=False, hovertemplate="%{x:.1%}<extra></extra>"))
        f.update_layout(showlegend=False, hovermode="closest", yaxis=dict(autorange="reversed", gridcolor=PANEL),
                        xaxis=dict(tickformat=".0%", range=[0, 0.7], showgrid=True, gridcolor=GRID,
                                   title="best validation balanced accuracy (chance: A 33.3%, B 50%)"))
        st.plotly_chart(f, width="stretch")

with tabs[3]:
    pick = st.segmented_control("Strategy", MAIN, default=HEAD, key="guide_pick") or HEAD
    g = GUIDE[pick]
    st.markdown(f"""<div class="card"><span class="pill {g['role'][1]}">{g['role'][0]}</span>
    <div style="font-size:1.25rem;font-weight:700;color:{INK};margin:.35rem 0 .2rem 0">{swatch(pick)}{pick}</div>
    <div class="note">{g['one']}</div></div>""", unsafe_allow_html=True)

    p_ = P[pick]
    c = st.columns(5)
    kpi(c[0], "Final value", usd(p_["Final value"]), f"buy & hold {usd(bh['Final value'])}", COL[pick])
    kpi(c[1], "Return", spct(p_["Return"]), f"vs buy & hold {spct(p_['Return'] - bh['Return'])} pts" if pick != "Buy & Hold" else "benchmark", COL[pick])
    kpi(c[2], "Sharpe", num(p_["Sharpe"]), f"buy & hold {num(bh['Sharpe'])}", COL[pick])
    kpi(c[3], "Max drawdown", pct(p_["Max drawdown"]), f"buy & hold {pct(bh['Max drawdown'])}", COL[pick])
    kpi(c[4], "Avg. exposure", pct(POS[pick].mean(), 0), "share of equity in COST", COL[pick])
    st.write("")

    l, r = st.columns([1, 1.25])
    with l:
        st.markdown('<div class="card"><h6>How it decides — every day</h6><ol class="steps">' +
                    "".join(f"<li>{s_}</li>" for s_ in g["steps"]) + "</ol></div>", unsafe_allow_html=True)
        st.markdown(f'<div class="card"><h6>Why it is in the study</h6><div class="note">{g["why"]}</div></div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"setting": list(g["params"]), "value": [str(v) for v in g["params"].values()]}),
                     width="stretch", hide_index=True)
    with r:
        st.markdown(f"##### {pick} vs buy & hold")
        f = base_fig(300, None, YFMT[0])
        items = []
        for k in dict.fromkeys([pick, "Buy & Hold"]):
            sr = series_y(E[k].dropna())
            f.add_trace(go.Scatter(x=sr.index, y=sr, name=k, line=dict(width=2.2, color=COL[k], dash=DASH.get(k, "solid")),
                                   hovertemplate="%{y:$,.0f}" if units_mode == "Value ($)" else "%{y:+.1%}"))
            items.append((k, sr.index[-1], float(sr.iloc[-1]), COL[k]))
        end_labels(f, items, YFMT[1], rmargin=190); f.update_layout(showlegend=False)
        st.plotly_chart(f, width="stretch")
        st.markdown("##### Position held (share of equity in COST)")
        f = base_fig(190, None, ".0%")
        f.add_trace(go.Scatter(x=POS.index, y=POS[pick], fill="tozeroy", line=dict(width=1.4, shape="hv", color=COL[pick]),
                               fillcolor="rgba(42,120,214,.10)" if pick == HEAD else None, hovertemplate="%{y:.0%}<extra></extra>"))
        f.update_layout(showlegend=False, yaxis=dict(range=[0, 1.08]), margin=dict(t=10))
        st.plotly_chart(f, width="stretch")

    if pick == "Track A":
        st.markdown("##### Network architecture (per seed; 5 seeds averaged)")
        n_in = cfg["A"]["lookback"] * N_FEAT_A; h1 = int(np.clip(round(2 / 3 * n_in + 3), 16, 64)); h2 = max(8, h1 // 2)
        n_par = (n_in * h1 + h1) + (h1 * h2 + h2) + (h2 * 3 + 3)
        st.markdown(f"""<div class="flow">
        <div class="box"><b>Input</b>{cfg['A']['lookback']} days × {N_FEAT_A} features<br>= {n_in:,} values</div><div class="arr">→</div>
        <div class="box"><b>Dense {h1}</b>ReLU · L2 {cfg['A']['l2']}</div><div class="arr">→</div>
        <div class="box"><b>Dropout {cfg['A']['dropout']}</b>training only</div><div class="arr">→</div>
        <div class="box"><b>Dense {h2}</b>ReLU</div><div class="arr">→</div>
        <div class="box out"><b>Softmax 3</b>P(SELL) · P(HOLD) · P(BUY)</div><div class="arr">→</div>
        <div class="box alt"><b>3 agents</b>BUY · SELL · HOLD cases</div><div class="arr">→</div>
        <div class="box alt"><b>Judge</b>+ ATR risk / stop</div></div>
        <div class="note">{n_par:,} trainable parameters per seed · Adam (lr {cfg['A']['lr']}) · batch 64 · ≤ 100 epochs, early stopping
        (patience 10) on a purged chronological 85/15 split · balanced class weights · label: next-day return beyond ±θ,
        θ = 0.5 × std of training returns.</div>""", unsafe_allow_html=True)
        l, r = st.columns(2)
        with l:
            st.markdown("**Agent scores (0–100)**")
            st.dataframe(pd.DataFrame([
                {"agent": "BUY", "score": "100·P(BUY) + 15·AMD bull + 10·ICT bull + 8·MR bull − 15·[RSI>75] − 20·[extreme vol]"},
                {"agent": "SELL", "score": "100·P(SELL) + 15·AMD bear + 10·ICT bear + 8·MR bear − 15·[RSI<25]"},
                {"agent": "HOLD", "score": "100·P(HOLD) + 15·[no structure signal] + 20·[extreme vol]"}]), width="stretch", hide_index=True)
            st.markdown(f"""<div class="note"><b>Judge rules.</b> HOLD if max P &lt; {q.MIN_TOP_PROB:.0%}. Otherwise the strongest case wins only if
            it is backed: BUY needs cash, no extreme volatility (ATR% above the training 95th percentile), no bearish structure, and
            AMD/ICT bullish support or P(BUY) ≥ {q.PROB_ACT:.0%}. SELL mirrors it and needs an open position.</div>""", unsafe_allow_html=True)
        with r:
            groups = {"Price / volume & technical": q.BASE_CORE + q.TECH, "Mean reversion": q.MR,
                      "AMD (accumulation–manipulation–distribution)": q.AMD, "ICT market structure": q.ICT}
            st.markdown(f"**{N_FEAT_A} input features**")
            st.dataframe(pd.DataFrame([{"group": g_, "count": len(v_), "features": ", ".join(v_)} for g_, v_ in groups.items()]),
                         width="stretch", hide_index=True, column_config={"features": st.column_config.TextColumn(width="large")})
        rf = pd.DataFrame(S["trackA"]["refits"])
        st.markdown("**Refits used in this window** (train rows purged by outcome date)")
        rf2 = pd.DataFrame({"refit": rf["year"].astype(str), "train rows": rf.train_rows, "last training outcome": rf.last_train_outcome,
                            "θ (HOLD band)": rf.theta.map(lambda v: pct(v, 2)), "ATR extreme": rf.atr_extreme.map(lambda v: pct(v, 2)),
                            "mean epochs": rf.epochs.map(np.mean).round(1)})
        st.dataframe(rf2, width="stretch", hide_index=True)
    elif pick == "Track B":
        l, r = st.columns([1.3, 1])
        with l:
            st.markdown("**19 input features**")
            st.dataframe(pd.DataFrame([{"feature": k, "meaning": v} for k, v in FEAT_B_DESC.items()]), width="stretch",
                         hide_index=True, height=420)
        with r:
            st.markdown("**Validation search 2012–2015 (top 8 of 21)**")
            b = searchB.sort_values("balanced_acc", ascending=False).head(8).copy()
            b["balanced acc."] = b.balanced_acc.map(pct); b["accuracy"] = b.accuracy.map(pct)
            st.dataframe(b[["H", "model", "param", "balanced acc.", "accuracy"]], width="stretch", hide_index=True)
            st.markdown("""<div class="note">Grid: horizon H ∈ {1, 3, 5} × logistic regression (C 0.01 / 0.1 / 1), gradient boosting
            (depth 2 / 3), random forest (leaf 20 / 50). Highest validation balanced accuracy wins; ties go to the simpler model.</div>""",
                        unsafe_allow_html=True)
    elif pick == HEAD:
        st.markdown("##### How the v2 strategy was selected (2012–2020, before any final-test result)")
        qual = pd.DataFrame(cfg["v2"]["qualification"])
        desc = {"V1 SMA200 filter": "w = 1 if Close > SMA200, else 0", "V2 SMA200 half": "w = 1 if Close > SMA200, else 0.5",
                "V3 Vol-target 25%": "w = min(1, 25% / rv20)", "V4 Risk overlay HGB": "w = 0.5 if P(20-day return < −5%) ≥ 50% (boosting)",
                "V5 Risk overlay LR": "as V4 with logistic regression"}
        qual.insert(1, "weight rule", qual.strategy.map(desc))
        qual["qualifies"] = qual.qualifies.map(lambda v: "✔" if v else "✘")
        qual["min sub-period Sharpe"] = qual.pop("min_sub_sharpe").map(num)
        st.dataframe(qual, width="stretch", hide_index=True)
        st.caption(f"Rule: {cfg['v2']['rule']}. No design qualified → selected: {cfg['v2']['selected']}.")
    elif pick == "5-day momentum":
        st.markdown("##### Leakage audit (executed live)")
        st.dataframe(pd.DataFrame([{"check": n, "result": "✔ PASS" if ok else "✘ FAIL"} for n, ok in audit_mom]),
                     width="stretch", hide_index=True)
        st.caption(f"Full window: accuracy {pct(acc_mom)} vs always-up {pct(up_mom)} · {s_mom['trades']} trades · "
                   f"costs {usd((s_mom['fees_usd'] + s_mom['slippage_usd']) * SCALE)}")
        tm = trades_mom.copy()
        if len(tm):
            tm["5-day return"] = tm["5-day return"].map(spct)
            st.dataframe(tm.tail(40), width="stretch", hide_index=True)

    st.markdown("##### All strategies side by side")
    extra = {"Track A": S["trackA"]["portfolio"]["FULL"], "Track A (NN only)": S["trackA"]["portfolio"]["NN"],
             "Track A (AMD only)": S["trackA"]["portfolio"]["AMD"], "Track B": S["trackB"]["portfolio"]["Model"],
             "Donchian 20/10": S["trackB"]["portfolio"]["Donchian 20/10"],
             "SMA50 vol-target": S["trackB"]["portfolio"]["SMA50 vol-target (no model)"],
             "Buy & Hold": S["trackB"]["portfolio"]["Buy&Hold"], "5-day momentum": s_mom}
    acc_map = {"Track A": A_["Accuracy"], "Track B": B_["Accuracy"], "Track C": C_ACC}
    rows = []
    for k, p in P.items():
        x = extra.get(k, {})
        rows.append({"Strategy": k, "Role": GUIDE[k]["role"][0].split("·")[0].strip() if k in GUIDE else "Track A ablation",
                     "Final value": p["Final value"], "Return": p["Return"], "Sharpe": p["Sharpe"], "Max drawdown": p["Max drawdown"],
                     "Volatility": p["Volatility"], "Avg. exposure": POS[k].mean() if k in POS else np.nan,
                     "Trades (full window)": str(x.get("trades", x.get("closed_trades", "—"))),
                     "Costs (full window)": (x.get("fees_usd", 0) + x.get("slippage_usd", 0)) * SCALE if x else np.nan,
                     "Prediction accuracy": acc_map.get(k, acc_mom if k == "5-day momentum" and not sub else np.nan)})
    T = pd.DataFrame(rows)
    for cn in ("Return", "Max drawdown", "Volatility", "Avg. exposure", "Prediction accuracy"):
        T[cn] = T[cn] * 100
    st.dataframe(T, width="stretch", hide_index=True, column_config={
        "Final value": st.column_config.NumberColumn(format="$%,.0f"), "Return": st.column_config.NumberColumn("Return %", format="%+.1f%%"),
        "Sharpe": st.column_config.NumberColumn(format="%.2f"), "Max drawdown": st.column_config.NumberColumn("Max DD %", format="%.1f%%"),
        "Volatility": st.column_config.NumberColumn("Vol. %", format="%.1f%%"),
        "Avg. exposure": st.column_config.ProgressColumn("Avg. exposure", min_value=0, max_value=100, format="%.0f%%"),
        "Costs (full window)": st.column_config.NumberColumn(format="$%,.0f"),
        "Prediction accuracy": st.column_config.NumberColumn("Accuracy %", format="%.1f%%")})
    st.caption("Accuracy applies to the forecasting strategies only (rules have no prediction target except momentum's up/down call). "
               "Trades and costs refer to the full window.")

    l, r = st.columns(2)
    with l:
        st.markdown("##### Risk vs return")
        f = base_fig(380, "Return", ".0%")
        for k, p in P.items():
            f.add_trace(go.Scatter(x=[p["Max drawdown"]], y=[p["Return"]], mode="markers+text", name=k, text=[k],
                                   textposition="top center", textfont=dict(size=11, color=INK2),
                                   marker=dict(size=14 if k == pick else 11, color=COL.get(k, MUTED), line=dict(color=PANEL, width=2)),
                                   hovertemplate=f"<b>{k}</b><br>max DD %{{x:.1%}} · return %{{y:+.1%}}<extra></extra>"))
        f.update_layout(showlegend=False, hovermode="closest", xaxis=dict(title="Max drawdown (closer to 0 = safer)", tickformat=".0%",
                        showgrid=True, gridcolor=GRID))
        st.plotly_chart(f, width="stretch")
    with r:
        fq = "ME" if (E.index[-1] - E.index[0]).days < 400 else "YE"
        st.markdown("##### " + ("Monthly returns" if fq == "ME" else "Calendar-year returns"))
        ks = [k for k in sel if k in MAIN] or ["Buy & Hold"]
        yr = pd.DataFrame({k: E[k].resample(fq).last().pct_change().fillna(E[k].resample(fq).last().iloc[0] / E[k].iloc[0] - 1) for k in ks})
        f = base_fig(380, None, ".0%")
        for k in yr:
            f.add_trace(go.Bar(x=yr.index.strftime("%b %Y") if fq == "ME" else yr.index.year, y=yr[k], name=k,
                               marker=dict(color=COL[k], cornerradius=3), hovertemplate="%{y:+.1%}"))
        f.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
        st.plotly_chart(f, width="stretch")

# ============================================================================== 3. MODEL INSIGHTS
with tabs[4]:
    c = st.columns(4)
    kpi(c[0], "Track A accuracy", pct(A_["Accuracy"]), f"majority-class baseline {pct(A_['Baseline accuracy (majority class)'])}", COL["Track A"])
    kpi(c[1], "Track A balanced accuracy", pct(A_["Balanced accuracy"]), "chance 33.3% (3 classes)", COL["Track A"])
    kpi(c[2], "Track B accuracy", pct(B_["Accuracy"]), f"always-up baseline {pct(B_['Baseline accuracy (always up)'])}", COL["Track B"])
    kpi(c[3], "Track B balanced accuracy", pct(B_["Balanced accuracy"]), "chance 50.0% (2 classes)", COL["Track B"])
    st.write("")

    st.markdown("##### What the models believed, day by day")
    which = st.segmented_control("Model", ["Track A · class probabilities", "Track B · P(up)"], default="Track A · class probabilities",
                                 key="insight_model") or "Track A · class probabilities"
    if which.startswith("Track A"):
        f = base_fig(340, None, ".0%")
        for k, colm in (("p_sell", "SELL"), ("p_hold", "HOLD"), ("p_buy", "BUY")):
            f.add_trace(go.Scatter(x=pA.index, y=pA[k], name=f"P({colm})", stackgroup="p",
                                   line=dict(width=0.6, color=CLS_COL[colm]), fillcolor=CLS_COL[colm], hovertemplate="%{y:.1%}"))
        f.add_hline(y=q.MIN_TOP_PROB, line=dict(color=INK2, width=1, dash="dot"))
        f.update_layout(yaxis=dict(range=[0, 1]), legend=dict(y=1.14))
        st.plotly_chart(f, width="stretch")
        st.caption(f"Stacked probabilities of the 5-seed ensemble (they sum to 100%). The judge ignores days whose top probability is "
                   f"below {q.MIN_TOP_PROB:.0%}. Largest P(BUY) in this period: {pct(pA.p_buy.max())}.")
    else:
        ok = ((pB.p_up > 0.5).astype(float) == pB.y)
        f = base_fig(340, None, ".0%")
        f.add_trace(go.Scatter(x=pB.index, y=pB.p_up, name="P(up)", line=dict(width=1.3, color=COL["Track B"]), hovertemplate="%{y:.1%}"))
        m_ = pB.y.notna()
        f.add_trace(go.Scatter(x=pB.index[m_ & ok], y=pB.p_up[m_ & ok], mode="markers", name="call correct",
                               marker=dict(symbol="circle", size=6 if len(pB) < 200 else 3, color=COL["Track B"]), hoverinfo="skip"))
        f.add_trace(go.Scatter(x=pB.index[m_ & ~ok], y=pB.p_up[m_ & ~ok], mode="markers", name="call wrong",
                               marker=dict(symbol="x", size=7 if len(pB) < 200 else 4, color=COL["Track A"]), hoverinfo="skip"))
        f.add_hline(y=0.5, line=dict(color=INK2, width=1, dash="dot"), annotation_text="long above 50%", annotation_position="top left")
        f.update_layout(legend=dict(y=1.14))
        st.plotly_chart(f, width="stretch")

    l, r = st.columns(2)
    with l:
        st.markdown("##### Accuracy vs baseline")
        comp = pd.DataFrame({"Model": [A_["Accuracy"], A_["Balanced accuracy"], B_["Accuracy"], B_["Balanced accuracy"]],
                             "Baseline / chance": [A_["Baseline accuracy (majority class)"], 1 / 3, B_["Baseline accuracy (always up)"], 0.5]},
                            index=["Track A accuracy", "Track A balanced acc.", "Track B accuracy", "Track B balanced acc."])
        f = base_fig(320, None, ".0%")
        f.add_trace(go.Bar(y=comp.index, x=comp["Model"], orientation="h", name="Model", marker=dict(color=ACCENT, cornerradius=3),
                           text=[pct(v) for v in comp["Model"]], textposition="outside", hovertemplate="%{x:.1%}"))
        f.add_trace(go.Bar(y=comp.index, x=comp["Baseline / chance"], orientation="h", name="Baseline / chance",
                           marker=dict(color="#c9c8c2", cornerradius=3), text=[pct(v) for v in comp["Baseline / chance"]],
                           textposition="outside", hovertemplate="%{x:.1%}"))
        f.update_layout(barmode="group", hovermode="y unified", xaxis=dict(tickformat=".0%", range=[0, 0.85], showgrid=True,
                        gridcolor=GRID), yaxis=dict(autorange="reversed", gridcolor=PANEL))
        st.plotly_chart(f, width="stretch")
    with r:
        st.markdown("##### Track B calibration · predicted vs realised up-rate")
        bb = pB[pB.y.notna()]
        if len(bb) >= 100:
            bins = pd.qcut(bb.p_up, 10, duplicates="drop")
            cal = bb.groupby(bins, observed=True).agg(pred=("p_up", "mean"), real=("y", "mean"), n=("y", "size"))
            f = base_fig(320, "realised up-rate", ".0%")
            f.add_trace(go.Scatter(x=[0.3, 0.7], y=[0.3, 0.7], mode="lines", name="perfect", line=dict(color=MUTED, dash="dot", width=1)))
            f.add_trace(go.Scatter(x=cal.pred, y=cal.real, mode="lines+markers", name="Track B", line=dict(color=COL["Track B"], width=2),
                                   marker=dict(size=8), customdata=cal.n, hovertemplate="pred %{x:.1%} → real %{y:.1%} · n=%{customdata}<extra></extra>"))
            f.update_layout(hovermode="closest", xaxis=dict(title="predicted P(up), decile mean", tickformat=".0%"))
            st.plotly_chart(f, width="stretch")
        else:
            st.info(f"Only {len(bb)} labelled decisions in this period — too few for a reliable calibration curve. "
                    "Choose the final-test or confirmation window to see it.")

    l, r = st.columns(2)

    def heat(cm, labels, title):
        share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        f = go.Figure(go.Heatmap(z=share, x=labels, y=labels, colorscale=[[0, "#f3f7fd"], [1, ACCENT]], showscale=False, zmin=0, zmax=1,
                                 text=[[f"{cm[i, j]}<br>{pct(share[i, j], 0)}" for j in range(len(labels))] for i in range(len(labels))],
                                 texttemplate="%{text}", hovertemplate="true %{y} → predicted %{x}<extra></extra>"))
        f.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), title=dict(text=title, font=dict(size=13)),
                        paper_bgcolor=PANEL, xaxis=dict(title="predicted"), yaxis=dict(title="true", autorange="reversed"))
        return f
    l.plotly_chart(heat(cmA, ["SELL", "HOLD", "BUY"], f"Track A confusion matrix (row %) · {nA:,} decisions"), width="stretch")
    r.plotly_chart(heat(cmB, ["down", "up"], f"Track B confusion matrix (row %) · {nB:,} decisions"), width="stretch")

    with st.expander("Full metric tables (all in %)"):
        l, r = st.columns(2)
        l.markdown("**Track A — MLP 3-class SELL / HOLD / BUY**")
        l.dataframe(pd.Series({k: pct(v) for k, v in A_.items()}, name="value").to_frame(), width="stretch")
        r.markdown("**Track B — gradient boosting up / down**")
        r.dataframe(pd.Series({k: pct(v) for k, v in B_.items()}, name="value").to_frame(), width="stretch")

    ya = yearly_acc(pA, pB)
    if len(ya) > 1:
        st.markdown("##### Accuracy by calendar year")
        metric = st.radio("Metric", ["accuracy", "balanced accuracy"], horizontal=True, label_visibility="collapsed")
        f = base_fig(340, None, ".0%")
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
        f.update_layout(showlegend=False); f.update_xaxes(dtick=1)
        st.plotly_chart(f, width="stretch")
        st.dataframe(pct_table(ya, ya.columns), width="stretch")

    with st.expander("Validation search (2012–2015) — how the frozen configurations were chosen"):
        l, r = st.columns(2)
        a = searchA.copy()
        a["val balanced accuracy"] = a.val_balanced_acc.map(pct); a["sd over 3 seeds"] = a.val_ba_std.map(lambda v: pct(v, 2))
        l.markdown("**Track A — 16 MLP trials (3 seeds each)**")
        l.dataframe(a[["lookback", "dropout", "l2", "lr", "val balanced accuracy", "sd over 3 seeds"]], width="stretch", hide_index=True)
        b = searchB.sort_values("balanced_acc", ascending=False).copy()
        for cnm in ("balanced_acc", "accuracy", "always_up_acc"):
            b[cnm] = b[cnm].map(pct)
        r.markdown("**Track B — 21 configurations (LR / HGB / RF × horizon)**")
        r.dataframe(b[["H", "model", "param", "balanced_acc", "accuracy", "always_up_acc"]].rename(columns={
            "balanced_acc": "balanced accuracy", "always_up_acc": "always-up accuracy"}), width="stretch", hide_index=True)

# ========================================================================== 4. DECISION INSPECTOR
with tabs[5]:
    days = list(pA.index)
    ss = st.session_state
    if ss.get("insp_day") not in days:
        ss["insp_day"] = days[-1]
    i0 = days.index(ss["insp_day"])
    b1, b2, b3, b4 = st.columns([1, 1, 1, 5])
    if b1.button("⏮ First", width="stretch"): ss["insp_day"] = days[0]
    if b2.button("◀ Previous", width="stretch", disabled=i0 == 0): ss["insp_day"] = days[max(0, i0 - 1)]
    if b3.button("Next ▶", width="stretch", disabled=i0 == len(days) - 1): ss["insp_day"] = days[min(len(days) - 1, i0 + 1)]
    with b4:
        t = st.select_slider("Decision date (close)", options=days, key="insp_day", format_func=lambda d: f"{d:%a %d %b %Y}",
                             label_visibility="collapsed")
    i = px_.index.get_loc(t)
    nxt = px_.index[i + 1] if i + 1 < len(px_) else None
    a_ = pA.loc[t]; b_ = pB.loc[t] if t in pB.index else None
    lg = log_full.set_index("decision_date").loc[t] if t in set(log_full.decision_date) else None
    cl = float(px_.Close.iloc[i]); r1 = cl / px_.Close.iloc[i - 1] - 1; r5 = cl / px_.Close.iloc[i - N_MOM] - 1
    vote = ["SELL", "HOLD", "BUY"][int(np.argmax([a_.p_sell, a_.p_hold, a_.p_buy]))]
    st.markdown(f"""<div class="note" style="margin:.2rem 0 .6rem 0">Decision at the close of <b>{t:%A %d %B %Y}</b> using data up to
    that close only → executed at the open of <b>{f"{nxt:%a %d %b %Y}" if nxt is not None else "the next session (not yet available)"}</b>.</div>""",
                unsafe_allow_html=True)

    c = st.columns(4)
    kpi(c[0], "COST close", f"${cl:,.2f}", f"1-day {spct(r1)} · 5-day {spct(r5)}", ACCENT)
    kpi(c[1], "Track A — judge", lg["executed"] if lg is not None else "—", f"network vote {vote} · {lg['reason'] if lg is not None else ''}", COL["Track A"])
    kpi(c[2], "Track B — P(up)", pct(b_.p_up) if b_ is not None else "—",
        (f"{'LONG' if b_.p_up > 0.5 else 'FLAT'} · target weight {pct(POS_full.loc[t, 'Track B'], 0)}") if b_ is not None else "", COL["Track B"])
    kpi(c[3], "5-day momentum", "LONG" if r5 > 0 else "CASH", f"C(t) ${cl:,.2f} vs C(t−5) ${px_.Close.iloc[i - N_MOM]:,.2f}", COL["5-day momentum"])
    st.write("")

    l, m, r = st.columns([1.1, 1, 1])
    with l:
        st.markdown("##### Track A probabilities")
        f = base_fig(230, None, ".0%")
        f.add_trace(go.Bar(x=[a_.p_sell, a_.p_hold, a_.p_buy], y=["SELL", "HOLD", "BUY"], orientation="h",
                           marker=dict(color=[CLS_COL["SELL"], CLS_COL["HOLD"], CLS_COL["BUY"]], cornerradius=3),
                           text=[pct(v) for v in (a_.p_sell, a_.p_hold, a_.p_buy)], textposition="outside", cliponaxis=False,
                           hovertemplate="%{x:.1%}<extra></extra>"))
        f.add_vline(x=q.MIN_TOP_PROB, line=dict(color=INK2, dash="dot", width=1))
        f.add_vline(x=q.PROB_ACT, line=dict(color=INK2, dash="dash", width=1))
        f.update_layout(showlegend=False, hovermode="closest", xaxis=dict(range=[0, 1], tickformat=".0%"), margin=dict(t=10, r=30))
        st.plotly_chart(f, width="stretch")
        st.caption(f"Dotted: {q.MIN_TOP_PROB:.0%} minimum conviction · dashed: {q.PROB_ACT:.0%} needed to act without structure support.")
    with m:
        st.markdown("##### Positions after this decision")
        rows_ = []
        for k in MAIN:
            v_ = POS_full.loc[t, k] if t in POS_full.index else np.nan
            if k == "Track C":
                evt = trackc_events(W).drop_duplicates("decision_date").set_index("decision_date")
                act = evt.action.get(t, "—")
            else:
                prev = POS_full[k].shift(1).get(t, np.nan)
                act = "BUY" if (v_ > 0 and not prev > 0) else ("SELL" if (prev > 0 and not v_ > 0) else "HOLD")
            rows_.append({"strategy": k, "action": act, "exposure": 100 * v_ if pd.notna(v_) else np.nan,
                          "value": E_full[k].asof(t) if k in E_full else np.nan})
        st.dataframe(pd.DataFrame(rows_), width="stretch", hide_index=True, column_config={
            "exposure": st.column_config.ProgressColumn("exposure", min_value=0, max_value=100, format="%.0f%%"),
            "value": st.column_config.NumberColumn("portfolio", format="$%,.0f")})
    with r:
        st.markdown("##### What happened next")
        if pd.notna(a_.fwd_ret) and a_.label >= 0:
            lab = ["SELL", "HOLD", "BUY"][int(a_.label)]
            st.markdown(f"""<div class="card note">
            <b>Next-day close-to-close return:</b> {spct(a_.fwd_ret, 2)}<br>
            HOLD band ±θ = ±{pct(a_.theta, 2)} → true class <b>{lab}</b><br>
            Track A network vote {vote} → <b>{"✔ correct" if lab == vote else "✘ wrong"}</b><br><br>
            <b>Next open → following open:</b> {spct(b_.fwd, 2) if b_ is not None and pd.notna(b_.fwd) else "—"}<br>
            Track B call {"UP" if b_ is not None and b_.p_up > 0.5 else "DOWN"} →
            <b>{("✔ correct" if (b_.p_up > 0.5) == bool(b_.y) else "✘ wrong") if b_ is not None and pd.notna(b_.y) else "pending"}</b>
            </div>""", unsafe_allow_html=True)
        else:
            st.info("The outcome of this decision is not known yet (it depends on sessions after the data end).")

    st.markdown("##### Context · COST price around the decision")
    w0, w1 = max(0, i - 60), min(len(px_) - 1, i + 20)
    pr = px_.Close.iloc[w0:w1 + 1]
    f = base_fig(300, "USD (adjusted)", "$,.0f")
    f.add_trace(go.Scatter(x=pr.index, y=pr, name="close", line=dict(width=1.6, color="#8fb6e8"), hovertemplate="%{y:$,.2f}"))
    f.add_trace(go.Scatter(x=pr.index, y=px_.Close.rolling(50).mean().iloc[w0:w1 + 1], name="SMA50",
                           line=dict(width=1, color=MUTED, dash="dot"), hovertemplate="%{y:$,.2f}"))
    f.add_vline(x=t, line=dict(color=INK, width=1.2))
    f.add_trace(go.Scatter(x=[t], y=[cl], mode="markers", marker=dict(size=11, color=COL["Track A"], line=dict(color=PANEL, width=2)),
                           name="decision", hoverinfo="skip"))
    f.update_layout(legend=dict(y=1.16))
    st.plotly_chart(f, width="stretch")

# ========================================================================= 5. LEDGER & INTEGRITY
with tabs[6]:
    if W == "review":
        L = pd.DataFrame([{**b["data"], "index": b["index"], "hash": b["hash"]} for b in chain])
        L["datetime"] = pd.to_datetime(L["datetime"])
        if "block_type" in L:     # commit + fill: one row per decision; keep a DECISION only while its FILL is pending
            bt = L["block_type"].fillna("DECISION+FILL")
            filled = set(L.loc[bt != "DECISION", "datetime"])
            L = L[(bt != "DECISION") | ~L["datetime"].isin(filled)]
            L = L[~bt.reindex(L.index).isin(["REVIEW_END", "CHAIN_START"])].reset_index(drop=True)   # summary blocks, not decisions
        if "track_c" in L:
            tcv = L.pop("track_c").map(lambda m_: m_ if isinstance(m_, dict) else {})
            L["LSTM μ %"] = tcv.map(lambda m_: m_.get("forecast_mu_pct", np.nan))
            L["seeds up"] = tcv.map(lambda m_: m_.get("seed_agree_up", np.nan))
        mv = L.pop("model_views_info_only") if "model_views_info_only" in L else None
        mv = mv.map(lambda m_: m_ if isinstance(m_, dict) else {}) if mv is not None else None
        for k in ("SELL", "HOLD", "BUY"):
            L[f"P({k})"] = mv.map(lambda m_: m_.get("trackA_probs", {}).get(k, np.nan)) if mv is not None else np.nan
        if mv is not None:
            L["P(up) B"] = mv.map(lambda m_: m_.get("trackB_p_up", np.nan))
        L["portfolio_after"] = L["portfolio_after"] * SCALE
        src = "blockchain_ledger.json"
        cs = chain[0]["data"] if chain and chain[0]["data"].get("block_type") == "CHAIN_START" else None
        if cs:
            st.caption("Source: blockchain_ledger.json — decisions of the main strategy, Track C (LSTM + 4 agents). "
                       "Oct–Nov blocks were logged on 1 Dec 2026 as late entries; Track A / Track B probabilities are info only.")
            rc_ = cs["replaces_chain"]
            st.markdown(f'<div class="card note"><b>Chain start (block 0).</b> {cs["disclosure"]}<br>Archived v2 chain: '
                        f'{rc_["blocks"]} blocks, file SHA-256 <code>{rc_["file_sha256"][:16]}…</code>, tip '
                        f'<code>{rc_["tip_hash"][:16]}…</code> → <code>{rc_["archived_as"]}</code></div>', unsafe_allow_html=True)
        else:
            st.caption("Source: blockchain_ledger.json — decisions of the pre-registered v2 Buy & Hold (the switch to Track C "
                       "is applied by the next cloud run). Track A / Track B probabilities are stored for information only.")
    else:
        L = log.rename(columns={"decision_date": "datetime", "executed": "action", "qty": "quantity",
                                "equity": "portfolio_after", "p_sell": "P(SELL)", "p_hold": "P(HOLD)", "p_buy": "P(BUY)"}).copy()
        L["portfolio_after"] = L["portfolio_after"] * SCALE
        src = f"A_{W}_FULL_daily_log.csv"
        st.caption(f"Source: cost_project/results/{src} — Track A's executed decisions (the blockchain holds only the review test).")
    counts = L.action.value_counts()
    c = st.columns(5)
    kpi(c[0], "Decisions", f"{len(L):,}", src, ACCENT)
    for j, k in enumerate(("BUY", "SELL", "STOP", "HOLD")):
        n_ = int(counts.get(k, 0) + (counts.get("BUY+STOP", 0) if k == "BUY" else 0))
        kpi(c[j + 1], f"{k} actions", f"{n_:,}", pct(n_ / max(len(L), 1)) + " of days", ACT_COL[k])
    st.write("")

    st.markdown("##### COST price with " + ("ledger-strategy executions" if W == "review" else "Track A executions"))
    pr = px_.Close.loc[L.datetime.min():L.datetime.max()]
    f = base_fig(380, "USD (adjusted close)", "$,.0f")
    f.add_trace(go.Scatter(x=pr.index, y=pr, name="COST close", line=dict(width=1.5, color="#8fb6e8"), hovertemplate="%{y:$,.2f}"))
    for k, sym in (("BUY", "triangle-up"), ("BUY+STOP", "triangle-up"), ("SELL", "triangle-down"), ("STOP", "x")):
        m_ = L[L.action == k]
        if len(m_):
            f.add_trace(go.Scatter(x=m_.datetime, y=pr.reindex(m_.datetime).values, mode="markers", name=k,
                                   marker=dict(symbol=sym, size=11, color=ACT_COL[k], line=dict(color=PANEL, width=1)),
                                   hovertemplate=f"{k} · %{{y:$,.2f}}<extra></extra>"))
    f.update_layout(legend=dict(y=1.12))
    st.plotly_chart(f, width="stretch")

    l, r = st.columns([1, 3])
    with l:
        acts = st.multiselect("Action", sorted(L.action.unique()), default=sorted(L.action.unique()) if W == "review"
                              else [a for a in sorted(L.action.unique()) if a != "HOLD"])
        q_ = st.text_input("Search (date or hash prefix)", placeholder="e.g. 2026-10-02 or 3fa9…")
    view = L[L.action.isin(acts)].copy()
    if q_:
        qq = q_.strip().rstrip("…").lower()
        view = view[view.datetime.dt.strftime("%Y-%m-%d").str.contains(qq) |
                    (view["hash"].str.lower().str.startswith(qq) if "hash" in view else False)]
    cols = ["datetime", "action", "P(SELL)", "P(HOLD)", "P(BUY)"] + (["P(up) B"] if "P(up) B" in view else []) + \
           ["quantity", "price", "portfolio_after"] + (["index", "hash"] if "hash" in view else [])
    view = view[cols].sort_values("datetime", ascending=False)
    view["datetime"] = view.datetime.dt.date
    for k in ("P(SELL)", "P(HOLD)", "P(BUY)", "P(up) B"):
        if k in view:
            view[k] = view[k] * 100
    with r:
        st.dataframe(view, width="stretch", hide_index=True, height=380, column_config={
            **{k: st.column_config.ProgressColumn(k, min_value=0, max_value=100, format="%.0f%%") for k in ("P(SELL)", "P(HOLD)", "P(BUY)", "P(up) B")},
            "price": st.column_config.NumberColumn(format="$%.2f"),
            "portfolio_after": st.column_config.NumberColumn("portfolio", format="$%,.0f"),
            "quantity": st.column_config.NumberColumn(format="%.2f"),
            "hash": st.column_config.TextColumn(width="medium")})
        st.download_button("⬇ Download filtered decisions (CSV)", view.to_csv(index=False).encode(), "cost_decisions.csv")

    st.markdown("##### Hash-chain verification")
    l, r = st.columns([1.4, 1])
    with l:
        f = go.Figure(go.Bar(x=[b["index"] for b in chain], y=[1] * len(chain),
                             marker=dict(color=["#1baf7a" if ok else "#c0392b" for ok in chain_status], cornerradius=2),
                             customdata=[[b["data"].get("datetime", "")[:10], b["data"].get("action", "genesis"), b["hash"][:16]] for b in chain],
                             hovertemplate="block %{x} · %{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}…<extra></extra>"))
        f.update_layout(height=140, margin=dict(l=10, r=10, t=10, b=30), paper_bgcolor=PANEL, plot_bgcolor=PANEL, bargap=0.15,
                        yaxis=dict(visible=False), xaxis=dict(title="block index (green = hash and link verified)", dtick=5))
        st.plotly_chart(f, width="stretch")
    with r:
        st.markdown(f"""<div class="card note">Each block stores <code>hash = SHA-256(index, data, prev_hash)</code>; editing any past
        decision breaks every later link. Verified on load: <b>{len(chain)} blocks, {len(bad_blocks)} broken</b><br>
        first {chain[0]['data'].get('datetime', '')[:10]} · last {chain[-1]['data'].get('datetime', '')[:10]} ·
        tip <code>{chain[-1]['hash'][:20]}…</code></div>""", unsafe_allow_html=True)
        if st.button("🔁 Re-verify now", help="Re-reads blockchain_ledger.json from disk and recomputes every hash."):
            load_chain.clear(); st.rerun()
    with st.expander("Try it: what a tampered block looks like (in memory only — the file is never modified)"):
        bi = st.slider("Block to tamper with", 1, len(chain) - 1, min(5, len(chain) - 1))
        fake = json.loads(json.dumps(chain)); fake[bi]["data"]["portfolio_after"] = float(fake[bi]["data"].get("portfolio_after", 0)) + 1.0
        broken = [b["index"] for j, b in enumerate(fake) if b["hash"] != block_hash(b) or (j and b["prev_hash"] != fake[j - 1]["hash"])]
        st.markdown(f'Adding **$1** to block {bi} → recomputed hash no longer matches: <span class="pill bad">block {broken[0]} '
                    f'invalid</span> and every later block would have to be re-mined to hide it.', unsafe_allow_html=True)

# ============================================================================== 6. LIVE SIGNAL
@st.cache_data(show_spinner=False)
def load_forward(mtimes):
    """Newest forward update written by cost_project/cost_forward.py (None if there is none yet)."""
    files = sorted(RES.glob("forward_*_summary.json"))
    if not files:
        return None, None
    fs = _j(files[-1]); sg = pd.read_csv(RES / files[-1].name.replace("_summary.json", "_signals.csv"), index_col=0, parse_dates=True)
    return fs, sg


with tabs[7]:
    fwd_s, fwd_sig = load_forward(tuple(p.stat().st_mtime for p in RES.glob("forward_*")))
    pend = (fwd_s or {}).get("pending_forward_signal") or _j(RES / "octnov_summary.json")["pending_forward_signal"]
    pS, pH, pBuy = pend["A_probs_SHB"]; pup = pend["B_p_up"]
    if fwd_s:
        prov = fwd_s["data_report"].get("provisional", fwd_s["data_report"].get("provisional_volume_warning"))
        st.markdown(f'<span class="pill ok">Updated to the close of {fwd_s["data_end"]}</span>'
                    f'<span class="pill info">{len(fwd_s["new_sessions"])} new session(s) after the frozen data end {fwd_s["frozen_data_end"]}: '
                    f'{", ".join(fwd_s["new_sessions"])}</span>'
                    f'<span class="pill ok">refit reproduces the locked run · max prob. diff A {fwd_s["reproduction"]["trackA_max_abs_prob_diff_vs_locked"]:.1e}'
                    f' · B {fwd_s["reproduction"]["trackB_max_abs_prob_diff_vs_locked"]:.0e}</span>'
                    + ('<span class="pill warn">latest bar is provisional (fetched the same day; Yahoo still revises it) — re-run cost_forward.py after the next close</span>' if prov else ""),
                    unsafe_allow_html=True)
    else:
        st.markdown('<span class="pill warn">No forward update yet — showing the signal at the frozen data end. '
                    'Run <code>cost_project/cost_forward.py</code> after each close.</span>', unsafe_allow_html=True)
    st.markdown(f"##### Decision at the close of {pd.Timestamp(pend['decision_date']):%A %d %B %Y} → executes at the next open")
    top = ["SELL", "HOLD", "BUY"][int(np.argmax([pS, pH, pBuy]))]
    judge = pend.get("A_judge") or ("HOLD" if max(pS, pH, pBuy) < q.MIN_TOP_PROB else top)
    c = st.columns(5)
    live = (fwd_s or {}).get("trackC_live") or {}
    pc = live.get("pending") or {}
    if not pc:                                               # fallback: pending row of the newest Track C event file
        evl = trackc_events("review")
        if len(evl) and pd.isna(evl.fill_date.iloc[-1]) and "units_before" in evl:
            pc = evl.iloc[-1].to_dict(); live = {"value_at_data_end": float(pc["portfolio_before"])}
    if pc:
        kpi(c[0], "Track C (main) — action", pc["action"],
            f"μ {pc['forecast_mu_%']:+.3f}% · {pc['seed_agree_up']:.0%} seeds up · target {pc['risk_target_weight']:.0%} · "
            f"value {usd(live['value_at_data_end'] * SCALE)}", COL["Track C"])
    else:
        kpi(c[0], "Track C (main) — action", "—", "no Track C forward run yet (next cloud run)", COL["Track C"])
    kpi(c[1], "Track A — judge", judge, f"network vote {top} · {pend.get('A_judge_reason', '')}", COL["Track A"])
    kpi(c[2], "Track B — P(up)", pct(pup), (f"LONG · target weight {pct(pend['B_target_weight'], 0)}" if "B_target_weight" in pend
                                           else ("LONG (vol-targeted)" if pup > 0.5 else "FLAT")), COL["Track B"])
    r5l = pend.get("momentum5_return")
    if r5l is None:
        r5l = px_.Close.iloc[-1] / px_.Close.iloc[-1 - N_MOM] - 1
    kpi(c[3], "5-day momentum", "LONG" if r5l > 0 else "CASH", f"5-day return {spct(r5l)}", COL["5-day momentum"])
    kpi(c[4], "COST close", f"${pend['close']:,.2f}" if "close" in pend else f"${px_.Close.iloc[-1]:,.2f}", f"{pend['decision_date']}", ACCENT)
    st.write("")
    if pc:
        st.markdown(f'<div class="card note"><b>Track C agents at this close.</b> Forecast: μ = {pc["forecast_mu_%"]:+.3f}% '
                    f'(seed spread {pc["forecast_sd_%"]:.3f}%, {pc["seed_agree_up"]:.0%} of 5 seeds up) → strategy '
                    f'<b>{pc["strategy_signal"]}</b> (τ = 0.05%) → risk: target weight <b>{pc["risk_target_weight"]:.0%}</b> '
                    f'({pc["risk_reason"]}) → execution: <b>{pc["action"]}</b> at the next open. '
                    f'Holding {pc["units_before"]:,.2f} shares, cash {usd(pc["cash_before"] * SCALE)}.</div>', unsafe_allow_html=True)
    l, r = st.columns(2)
    with l:
        f = base_fig(260, None, ".0%")
        f.add_trace(go.Bar(x=[pS, pH, pBuy], y=["SELL", "HOLD", "BUY"], orientation="h",
                           marker=dict(color=[CLS_COL["SELL"], CLS_COL["HOLD"], CLS_COL["BUY"]], cornerradius=3),
                           text=[pct(v) for v in (pS, pH, pBuy)], textposition="outside", hovertemplate="%{x:.1%}<extra></extra>"))
        f.add_vline(x=q.MIN_TOP_PROB, line=dict(color=INK2, dash="dot", width=1))
        f.update_layout(showlegend=False, hovermode="closest", xaxis=dict(range=[0, 1], tickformat=".0%"),
                        title=dict(text="Track A class probabilities (5-seed ensemble)", font=dict(size=13)))
        st.plotly_chart(f, width="stretch")
    with r:
        f = go.Figure(go.Indicator(mode="gauge+number", value=100 * pup, number=dict(suffix="%", font=dict(size=34, color=INK)),
                                   title=dict(text="Track B · P(next open-to-open up)", font=dict(size=13, color=INK2)),
                                   gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=COL["Track B"]),
                                              threshold=dict(line=dict(color=INK, width=2), value=50),
                                              steps=[dict(range=[0, 50], color="#f4f4f2"), dict(range=[50, 100], color="#eef8f3")])))
        f.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor=PANEL)
        st.plotly_chart(f, width="stretch")

    if fwd_s is not None:
        st.markdown("##### Signal history since 1 Oct 2026 (same refit; new sessions highlighted)")
        f = base_fig(300, None, ".0%")
        f.add_trace(go.Scatter(x=fwd_sig.index, y=fwd_sig.p_buy, name="Track A P(BUY)", line=dict(color=CLS_COL["BUY"], width=1.8),
                               hovertemplate="%{y:.1%}"))
        f.add_trace(go.Scatter(x=fwd_sig.index, y=fwd_sig.p_hold, name="Track A P(HOLD)", line=dict(color=MUTED, width=1.4, dash="dot"),
                               hovertemplate="%{y:.1%}"))
        f.add_trace(go.Scatter(x=fwd_sig.index, y=fwd_sig.p_up, name="Track B P(up)", line=dict(color=COL["Track B"], width=1.8, dash="dash"),
                               hovertemplate="%{y:.1%}"))
        nw = fwd_sig.index[fwd_sig.new_session]
        if len(nw):
            f.add_vrect(x0=nw[0] - pd.Timedelta(hours=12), x1=nw[-1] + pd.Timedelta(hours=12), fillcolor="#fdf8ec", line_width=0,
                        annotation_text="new", annotation_position="top left")
        f.add_hline(y=0.5, line=dict(color=INK2, width=1, dash="dot"))
        f.update_layout(yaxis=dict(range=[0, 1]), legend=dict(y=1.15))
        st.plotly_chart(f, width="stretch")
        evf = trackc_events("review")
        if "forecast_mu_%" in evf:
            st.markdown("##### Track C forecast since 1 Oct 2026 (LSTM μ, next open-to-open return)")
            f = base_fig(260, None, ".2f")
            f.add_trace(go.Bar(x=evf.decision_date, y=evf["forecast_mu_%"], name="LSTM μ (%)", marker=dict(color=COL["Track C"]),
                               hovertemplate="%{y:+.3f}%<extra></extra>"))
            for yv in (0.05, -0.05):
                f.add_hline(y=yv, line=dict(color=INK2, width=1, dash="dot"))
            f.update_layout(showlegend=False, yaxis=dict(title="forecast %, dotted = ±τ"))
            st.plotly_chart(f, width="stretch")
        nd = [] if live else fwd_s.get("v2_new_decisions_not_in_ledger", [])
        if nd:
            st.markdown(f'<div class="card note"><b>Headline decisions made after the ledger\'s last block</b> (not yet written to '
                        f'<code>blockchain_ledger.json</code>): ' + " · ".join(f"{x['decision_date']} {x['action']} → filled {x['fill_date']}, "
                        f"portfolio {usd(x['portfolio_after'] * SCALE)}" for x in nd) + "</div>", unsafe_allow_html=True)
    st.markdown(f"""<div class="card note">The models were refit once on data with outcomes before 1 Oct 2026 and are not retrained
    on new data; a forward update only re-creates that same refit (checked against the locked run) and scores the new sessions.
    The last block in the decision ledger is <b>{chain[-1]['data'].get('action', '—')}</b> ({chain[-1]['data'].get('datetime', '')[:10]}).
    <b>Main strategy: Track C (LSTM + 4 agents), chosen on 1 Dec 2026 after the results were known; the pre-registered v2
    selection was {v2['selected_v2']}.</b> Signals are hypothetical research output, not advice.</div>""",
                unsafe_allow_html=True)

# ============================================================================== 7. METHODOLOGY
with tabs[8]:
    st.markdown("##### Research timeline")
    tl = [("Train", "1986", "2011-12-31", "#c9c8c2"), ("Validation (tuning)", "2012-01-01", "2015-12-31", "#eda100"),
          ("Confirmation", "2016-01-01", "2020-12-31", "#e87ba4"), ("Final test (locked)", "2021-01-01", "2026-09-30", "#eb6834"),
          ("Review $1M", "2026-10-01", "2026-11-30", "#2a78d6")]
    f = go.Figure()
    for name, a0, a1, colr in tl:
        x0 = pd.Timestamp(a0 if len(a0) > 4 else f"{a0}-07-09"); x1 = pd.Timestamp(a1)
        f.add_trace(go.Bar(x=[(x1 - x0).days * 86400000], base=[x0], y=["protocol"], orientation="h", name=name,
                           marker=dict(color=colr, cornerradius=3), hovertemplate=f"<b>{name}</b><br>{x0:%d %b %Y} → {x1:%d %b %Y}<extra></extra>"))
    f.update_layout(height=150, barmode="stack", margin=dict(l=10, r=10, t=10, b=30), paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                    xaxis=dict(type="date"), yaxis=dict(visible=False), legend=dict(orientation="h", y=-0.5), hovermode="closest")
    st.plotly_chart(f, width="stretch")
    st.caption("The final test is shown up to 30 Sep 2026; its executed files continue to the data end, overlapping the review window "
               "(recorded as a caveat in AUDIT_NOTES.md §6l).")

    l, r = st.columns(2)
    with l:
        st.markdown("##### Leakage controls")
        st.markdown("""<div class="card note">
        • Features use only data available at the close of day <i>t</i>; orders fill at the <b>next open</b>.<br>
        • A training label is used only if its full outcome ends <b>strictly before</b> the refit boundary (purging).<br>
        • Scalers, class weights, θ and ATR thresholds are fitted on training rows only.<br>
        • Hyperparameters chosen on 2012–2015; 2016–2020 checked without retuning; final test opened once and locked
          (<code>HOLDOUT_LOCK.json</code>); the review test likewise (<code>OCTNOV_LOCK.json</code>).<br>
        • The v2 strategy was selected on 2012–2020 before the final test.<br>
        • Every model number on this page comes from executed result files; this dashboard never trains or selects.
        </div>""", unsafe_allow_html=True)
        st.markdown("##### Execution & cost model")
        st.markdown("""<div class="card note">Decision at the close of day <i>t</i> → fill at the open of <i>t+1</i> ·
        fee 0.10% + slippage 0.05% on every buy and sell · Track A: 2% equity risk per trade, ATR stop clip(2·ATR%, 3%, 20%) ·
        Track B / rules: volatility-targeted weights, 10-point rebalance band · no leverage, no shorting.</div>""", unsafe_allow_html=True)
        st.markdown("##### Glossary")
        st.dataframe(pd.DataFrame([
            ("Balanced accuracy", "Average recall over classes — 33.3% (A) / 50% (B) is chance even when classes are imbalanced."),
            ("Majority / always-up baseline", "Accuracy of always predicting the most common class — the bar a model must beat."),
            ("Sharpe ratio", "Mean daily return / its std × √252."), ("Max drawdown", "Worst fall from a previous peak."),
            ("Purging", "Dropping training rows whose label outcome falls after the refit date."),
            ("AMD / ICT", "Price-structure patterns (accumulation–manipulation–distribution; breaks of structure, liquidity sweeps, gaps)."),
            ("Walk-forward", "Refit every year on all past data, predict the next year, never the reverse.")],
            columns=["term", "meaning"]), width="stretch", hide_index=True)
    with r:
        st.markdown("##### Walk-forward refits (Track A, this window)")
        rf = pd.DataFrame(S["trackA"]["refits"])
        rf["θ (HOLD band)"] = rf.theta.map(lambda v: pct(v, 2)); rf["ATR extreme"] = rf.atr_extreme.map(lambda v: pct(v, 2))
        rf["mean epochs"] = rf.epochs.map(np.mean).round(1)
        st.dataframe(rf[["year", "train_rows", "fit_rows", "inner_val_rows", "last_train_outcome", "θ (HOLD band)",
                         "ATR extreme", "mean epochs"]], width="stretch", hide_index=True)
        st.markdown("##### Recent project-ledger events")
        ev = pd.DataFrame([{"#": b["index"], "time (UTC)": b["timestamp"][:16].replace("T", " "), "type": b["event_type"],
                            "detail": str(b["data"].get("text") or b["data"].get("file") or b["data"].get("step_key") or "")[:90]}
                           for b in proj_chain[-12:]][::-1])
        st.dataframe(ev, width="stretch", hide_index=True)
        st.markdown("##### Data provenance")
        st.markdown(f"""<div class="note">Source: Yahoo Finance via yfinance, auto-adjusted (total return) ·
        {rep['COST']['rows']:,} rows · {rep['COST']['start']} → {rep['COST']['end']}<br>
        SHA-256 <code>{rep['COST']['sha256']}</code> · environment: Python {cfg['A']['env']['python']},
        scikit-learn {cfg['A']['env']['scikit-learn']}, TensorFlow {cfg['A']['env']['tensorflow']}</div>""", unsafe_allow_html=True)

st.markdown(f'<div class="note" style="margin-top:1.5rem;border-top:1px solid {GRID};padding-top:.6rem">'
            'Hypothetical, cost-inclusive backtest for academic evaluation. Past simulated performance does not '
            'establish future profitability. Not investment advice.</div>', unsafe_allow_html=True)
