import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

DB = Path("qnt_paper.db")
st.set_page_config(page_title="QNT Paper Dashboard", layout="wide")
st.title("QNT — Paper Trading Dashboard")
st.caption("Simulation only · virtual balance · no exchange or broker connection")

if not DB.exists():
    st.info("No paper database yet. Run `python run_daily.py` after setting up the model bundle and ledgers.")
    st.stop()

con = sqlite3.connect(DB)
account = pd.read_sql_query("SELECT * FROM account WHERE id=1", con)
equity = pd.read_sql_query("SELECT * FROM equity ORDER BY date", con)
decisions = pd.read_sql_query("SELECT * FROM decisions ORDER BY date DESC LIMIT 30", con)
fills = pd.read_sql_query("SELECT * FROM fills ORDER BY date DESC LIMIT 30", con)
runs = pd.read_sql_query("SELECT * FROM engine_runs ORDER BY id DESC LIMIT 5", con)
con.close()

if not account.empty:
    a = account.iloc[0]
    latest_price = float(equity.iloc[-1]["close"]) if not equity.empty else 0.0
    total = float(a["cash"]) + float(a["units"]) * latest_price
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Virtual equity", f"${total:,.2f}")
    c2.metric("Virtual cash", f"${a['cash']:,.2f}")
    c3.metric("QNT units", f"{a['units']:,.6f}")
    c4.metric("Pending signal", str(a["pending_signal"]))

st.subheader("Virtual equity history")
if not equity.empty:
    equity["date"] = pd.to_datetime(equity["date"])
    st.line_chart(equity.set_index("date")["equity"])
    st.dataframe(equity.tail(20), use_container_width=True, hide_index=True)
else:
    st.info("Equity history will appear after the first paper run.")

st.subheader("Recent model decisions")
if not decisions.empty:
    decisions["probabilities"] = decisions["probabilities"].apply(
        lambda x: ", ".join(f"{k}: {v:.3f}" for k,v in json.loads(x).items())
    )
    st.dataframe(decisions, use_container_width=True, hide_index=True)
else:
    st.info("No decisions recorded yet.")

st.subheader("Recent simulated fills")
st.dataframe(fills, use_container_width=True, hide_index=True)

st.subheader("Recent engine runs")
st.dataframe(runs[["ran_at_utc","latest_candle","status"]] if not runs.empty else runs,
             use_container_width=True, hide_index=True)
