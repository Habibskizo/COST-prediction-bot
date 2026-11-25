"""PAPER-ONLY dashboard for the frozen Oct-Nov 2026 test.  Run:  streamlit run qnt_audit/dashboard_paper.py"""
import json
import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qnt_core as q  # noqa: E402

R = lambda *p: os.path.join(ROOT, *p)
SEALED, CLEAN_TREND = pd.Timestamp("2026-11-19"), pd.Timestamp("2026-11-22")
st.set_page_config(page_title="QNT paper test", layout="wide")
st.title("QNT/USD frozen-model paper test · 1 Oct → 30 Nov 2026")
st.caption("Simulation only · virtual USD 1,000,000 · fee 0.10% + slippage 0.05% per side · no exchange connection · "
           "not evidence of profitability")


@st.cache_data(ttl=300)
def load():
    eq_mlp = pd.read_csv(R("audit_results", "oct_nov_equity_curves.csv"), index_col=0, parse_dates=True)
    eq_tr = pd.read_csv(R("audit_results", "trend_regime_test_equity.csv"), index_col=0, parse_dates=True) \
        if os.path.exists(R("audit_results", "trend_regime_test_equity.csv")) else None
    log = pd.read_csv(R("audit_results", "oct_nov_FULL_daily_log.csv"), parse_dates=["decision_date", "fill_date"])
    return eq_mlp, eq_tr, log


eq_mlp, eq_tr, log = load()
last = eq_mlp.index[-1]
c = st.columns(5)
c[0].metric("Frozen MLP (headline)", f"${eq_mlp['FULL'].iloc[-1]:,.0f}", f"{100*(eq_mlp['FULL'].iloc[-1]/1e6-1):+.2f}%")
if eq_tr is not None:
    c[1].metric("Trend-regime LR (post-hoc design)", f"${eq_tr['MODEL strategy'].iloc[-1]:,.0f}",
                f"{100*(eq_tr['MODEL strategy'].iloc[-1]/1e6-1):+.2f}%")
c[2].metric("Buy & hold QNT", f"${eq_mlp['Buy&Hold'].iloc[-1]:,.0f}", f"{100*(eq_mlp['Buy&Hold'].iloc[-1]/1e6-1):+.2f}%")
c[3].metric("Always cash", "$1,000,000", "0.00%")
c[4].metric("Valued at close of", str(last.date()), "complete" if last >= pd.Timestamp("2026-11-30") else "in progress",
            delta_color="off")

fig = go.Figure()
for col, name in [("FULL", "Frozen MLP + agents (FULL)"), ("NN", "MLP only"), ("Buy&Hold", "Buy & hold"), ("Always HOLD", "Cash")]:
    fig.add_scatter(x=eq_mlp.index, y=eq_mlp[col], name=name, mode="lines")
if eq_tr is not None:
    fig.add_scatter(x=eq_tr.index, y=eq_tr["MODEL strategy"], name="Trend-regime LR", mode="lines")
fig.add_vrect(x0=eq_mlp.index[0], x1=SEALED, fillcolor="grey", opacity=0.08, line_width=0,
              annotation_text="previously viewed", annotation_position="top left")
fig.add_vline(x=SEALED, line_dash="dot")
fig.update_layout(height=420, yaxis_title="USD", legend=dict(orientation="h"), margin=dict(t=30))
st.plotly_chart(fig, width="stretch")

st.subheader("Hash-linked decision ledgers")
lc = st.columns(2)
for col, (path, title) in zip(lc, [("paper_ledger_frozen_20260930.json", "Frozen MLP ledger"),
                                    ("paper_ledger_trend_regime_20260930.json", "Trend-regime ledger")]):
    with col:
        if not os.path.exists(R(path)):
            st.info(f"{title}: not created yet"); continue
        try:
            chain = q.ledger_load(R(path)); ok, msg = q.ledger_valid(chain)
        except ValueError as e:
            ok, msg, chain = False, str(e), []
        (st.success if ok else st.error)(f"{title}: {len(chain)} blocks · {msg}")
        if chain:
            df = pd.DataFrame([{**b["data"], "hash": b["hash"][:12], "prev": b["prev_hash"][:12]} for b in chain])
            df = df.drop(columns=[c for c in ("data_sha256", "p") if c in df], errors="ignore")
            st.dataframe(df.iloc[::-1], height=320, width="stretch")

st.subheader("Executed MLP trades")
st.dataframe(log[log.executed != "HOLD"][["decision_date", "fill_date", "signal", "executed", "qty", "price", "equity"]],
             width="stretch")
if os.path.exists(R("audit_results", "integrity_checks.json")):
    ic = json.load(open(R("audit_results", "integrity_checks.json")))
    n_ok = sum(1 for _, ok, _ in ic["checks"] if ok)
    st.subheader(f"Integrity checks: {n_ok}/{len(ic['checks'])} passed")
    st.dataframe(pd.DataFrame(ic["checks"], columns=["check", "pass", "detail"]), width="stretch")
with st.expander("Report (oct_nov_report.md)"):
    st.markdown(open(R("audit_results", "oct_nov_report.md"), encoding="utf-8").read())
