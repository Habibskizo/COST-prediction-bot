"""Create QNT_Final_Corrected_Research_AUDITED.ipynb from the original (never modifies the original).

Every patch is (cell, old, new); each `old` must occur exactly once in that cell or the script aborts.
Outputs are cleared in the copy so no stale cached result can be mistaken for a fresh one.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "QNT_Final_Corrected_Research.ipynb")
DST = os.path.join(ROOT, "QNT_Final_Corrected_Research_AUDITED.ipynb")
DISABLED = "# [AUDIT] Disabled: {why}\n# Original line kept for traceability:\n# {orig}\n"

P = []  # (cell, old, new)

# --- H3: no environment / data mutation from inside the notebook
for c in (1, 5, 10):
    P.append((c, None, "pip"))
P.append((2, None, "updater"))
P.append((6, None, "yfinance"))
P.append((0, "L = Blockchain()",
          "L = Blockchain(path=\"project_ledger_audited_run.json\", snapshots=False)  # [AUDIT] separate journal; "
          "original project_ledger.json is not modified"))

# --- central configuration (Phase 7)
P.append((12, "STEP, LOOKBACK, THETA_MULT = 30, 5, 0.5    # retrain every 30 days",
          "STEP, LOOKBACK, THETA_MULT = 30, 5, 0.5    # retrain every 30 days\n"
          "HORIZON = 1                                # [AUDIT] one-day target (class 0=SELL,1=HOLD,2=BUY)\n"
          "CLASS_ORDER = [\"SELL\", \"HOLD\", \"BUY\"]\n"
          "# [AUDIT] Window roles. WF confirmation (2024-01-01..2026-09-29) was used to choose BEST.\n"
          "# The 2-year holdout, the 2026-09-30 'final' window and the 60-obs window OVERLAP it and were\n"
          "# viewed in earlier runs: report them as COMPROMISED, never as sealed evidence.\n"
          "# The only sealed test is the frozen forward paper test in qnt_audit/ (decisions >= 2026-11-19)."))
P.append((12, "df = df.drop(columns=[\"Adj Close\"], errors=\"ignore\")",
          "df = df.drop(columns=[\"Adj Close\"], errors=\"ignore\")\n"
          "assert not df.index.has_duplicates and len(pd.date_range(df.index.min(), df.index.max()).difference(df.index)) == 0, "
          "\"[AUDIT] duplicate or missing daily rows\"\n"
          "import hashlib as _hl\nDATA_SHA256 = _hl.sha256(open(CSV_PATH, 'rb').read()).hexdigest()\nprint('data sha256', DATA_SHA256[:16])"))

# --- H1: ATR_EXTREME from pre-confirmation history only
P.append((13, "ATR_EXTREME = d.atr_pct.loc[:TRAIN_END].quantile(0.95)       # \"extreme volatility\" level, from training data only",
          "d[\"next_date\"] = pd.Series(d.index, index=d.index).shift(-HORIZON)   # [AUDIT] explicit label outcome date\n"
          "def atr_extreme_before(boundary):\n"
          "    \"\"\"[AUDIT] 95th pct of ATR% on rows strictly before `boundary` (per evaluation track).\"\"\"\n"
          "    return float(d.loc[d.index < pd.Timestamp(boundary), \"atr_pct\"].quantile(0.95))\n"
          "ATR_EXTREME = atr_extreme_before(WF_START)   # [AUDIT] was .loc[:TRAIN_END] -> covered the whole confirmation period"))

# --- C2: purged make_split
P.append((15, "    idx = d.index[lookback-1:]; fwd = d[\"fwd_ret\"].values[lookback-1:]\n"
              "    theta = theta_mult * np.nanstd(fwd[idx < VAL_START])            # threshold from the training part only\n"
              "    y = np.where(fwd > theta, 2, np.where(fwd < -theta, 0, 1))      # 0=SELL 1=HOLD 2=BUY\n"
              "    tr = np.where((idx < VAL_START) & ~np.isnan(fwd))[0]\n"
              "    va = np.where((idx >= VAL_START) & (idx <= VAL_END) & ~np.isnan(fwd))[0]",
          "    idx = d.index[lookback-1:]; fwd = d[\"fwd_ret\"].values[lookback-1:]\n"
          "    nxt = pd.DatetimeIndex(d[\"next_date\"].values[lookback-1:])\n"
          "    # [AUDIT] purge: a label is usable only if its outcome date is strictly before the boundary\n"
          "    tr = np.where((idx < VAL_START) & ~np.isnan(fwd) & (nxt < VAL_START))[0]\n"
          "    va = np.where((idx >= VAL_START) & ~np.isnan(fwd) & (nxt <= VAL_END))[0]\n"
          "    theta = theta_mult * np.nanstd(fwd[tr])                         # threshold from eligible training labels only\n"
          "    y = np.where(fwd > theta, 2, np.where(fwd < -theta, 0, 1))      # 0=SELL 1=HOLD 2=BUY"))

P.append((15, "    sc = RobustScaler().fit(Xw[tr])                                  # scaler fitted on training only\n"
              "    return dict(Xtr=sc.transform(Xw[tr]), ytr=y[tr], Xva=sc.transform(Xw[va]), yva=y[va],\n"
              "                fva=fwd[va], dva=idx[va], theta=theta)",
          "    cut = int(len(tr) * 0.85)                                        # [AUDIT] purged inner split for early stopping\n"
          "    iv = tr[cut:]; fit = tr[:cut][nxt[tr[:cut]] < idx[iv[0]]]\n"
          "    sc = RobustScaler().fit(Xw[fit])                                 # scaler fitted on inner-fit rows only\n"
          "    return dict(Xtr=sc.transform(Xw[tr]), ytr=y[tr], Xva=sc.transform(Xw[va]), yva=y[va],\n"
          "                fva=fwd[va], dva=idx[va], theta=theta,\n"
          "                Xfit=sc.transform(Xw[fit]), yfit=y[fit], Xiv=sc.transform(Xw[iv]), yiv=y[iv], fiv=fwd[iv])"))
# M1: early stopping no longer uses the validation window that is also used for scoring
P.append((19, "    Sx = make_split(features, lookback); rows = []\n    for s in seeds:\n"
              "        m, h = train_with_curves(Sx, epochs=100, seed=SEED + s, early_stop=True, **mk)",
          "    Sx = make_split(features, lookback); rows = []\n"
          "    Si = dict(Sx, Xtr=Sx[\"Xfit\"], ytr=Sx[\"yfit\"], Xva=Sx[\"Xiv\"], yva=Sx[\"yiv\"], fva=Sx[\"fiv\"])   # [AUDIT] early-stop on inner split\n"
          "    for s in seeds:\n"
          "        m, h = train_with_curves(Si, epochs=100, seed=SEED + s, early_stop=True, **mk)"))

# --- C2: purged legacy walk_forward
P.append((16, "    idx = d.index[lookback-1:]; fwd = d[\"fwd_ret\"].values[lookback-1:]\n"
              "    theta = THETA_MULT * np.nanstd(fwd[idx < start])",
          "    idx = d.index[lookback-1:]; fwd = d[\"fwd_ret\"].values[lookback-1:]\n"
          "    nxt = pd.DatetimeIndex(d[\"next_date\"].values[lookback-1:])\n"
          "    theta = THETA_MULT * np.nanstd(fwd[(idx < start) & (nxt < start)])   # [AUDIT] purged theta"))
P.append((16, "        trn = np.where((idx < fs) & ~np.isnan(fwd))[0]\n"
              "        te  = np.where((idx >= fs) & (idx < fe))[0]\n"
              "        cut = int(len(trn) * 0.85)\n"
              "        sc = RobustScaler().fit(Xw[trn[:cut]])\n"
              "        Xtr, ytr = sc.transform(Xw[trn[:cut]]), y_all[trn[:cut]]",
          "        trn = np.where((idx < fs) & ~np.isnan(fwd) & (nxt < fs))[0]      # [AUDIT] outer purge\n"
          "        te  = np.where((idx >= fs) & (idx < fe))[0]\n"
          "        cut = int(len(trn) * 0.85)\n"
          "        fit = trn[:cut][nxt[trn[:cut]] < idx[trn[cut]]]                  # [AUDIT] inner purge\n"
          "        sc = RobustScaler().fit(Xw[fit])\n"
          "        Xtr, ytr = sc.transform(Xw[fit]), y_all[fit]"))

# --- H2: confirmation uses the validation-selected config (no hard-coding)
P.append((22, "mk = {\n    \"dropout\": 0.2,\n    \"l2\": 0.0001,\n    \"lr\": 0.0003\n}",
          "# [AUDIT] derived from BEST_CFG instead of hard-coded values (the cached run happened to match)\n"
          "mk = dict(dropout=float(BEST_CFG.dropout), l2=float(BEST_CFG.l2), lr=float(BEST_CFG.lr))\n"
          "BEST_LB = int(BEST_CFG.lookback)\nFROZEN_MK, FROZEN_LB = dict(mk), BEST_LB"))

# --- simulator: explicit atr_extreme (no hidden global)
P.append((26, "def make_ctx(r, prow):", "def make_ctx(r, prow, atr_extreme):"))
P.append((26, "\"extreme_vol\": bool(r.atr_pct > ATR_EXTREME)}", "\"extreme_vol\": bool(r.atr_pct > atr_extreme)}"))
P.append((26, "             use_stop=USE_STOP, use_atr_sizing=USE_ATR_SIZING, ledger=None):",
          "             use_stop=USE_STOP, use_atr_sizing=USE_ATR_SIZING, ledger=None, atr_extreme=None):\n"
          "    if atr_extreme is None:\n"
          "        raise ValueError(\"[AUDIT] pass atr_extreme fitted on data before this track's first decision\")"))
P.append((26, "        c = make_ctx(r, prow)", "        c = make_ctx(r, prow, atr_extreme)"))
P.append((27, "preds = WF[BEST]", "preds = WF[BEST]\nATR_CONF = atr_extreme_before(WF_START)   # [AUDIT] confirmation track"))
P.append((27, "    res[mode], curves[mode], _ = run(preds, mode)", "    res[mode], curves[mode], _ = run(preds, mode, atr_extreme=ATR_CONF)"))
P.append((28, "fee_tab = {f\"{f:.2%}\": run(preds, \"FULL\", fee=f)[0] for f in [0.0005, 0.001, 0.003]}",
          "fee_tab = {f\"{f:.2%}\": run(preds, \"FULL\", fee=f, atr_extreme=ATR_CONF)[0] for f in [0.0005, 0.001, 0.003]}"))
P.append((28, "print(\"== Without the September 2026 spike (data stops 2026-09-30) ==\")\n"
              "display(pd.DataFrame({\"with spike\": run(preds, \"FULL\")[0], \"without\": run(preds.loc[:\"2026-09-30\"], \"FULL\")[0]}).T.round(2))",
          "print(\"== Without the September 2026 spike: confirmation truncated at 2026-08-31 ==\")   # [AUDIT] old version compared a series with itself\n"
          "display(pd.DataFrame({\"with spike\": run(preds, \"FULL\", atr_extreme=ATR_CONF)[0], "
          "\"without (to 2026-08-31)\": run(preds.loc[:\"2026-08-31\"], \"FULL\", atr_extreme=ATR_CONF)[0]}).T.round(2))"))
P.append((28, "real = run(preds, \"FULL\")[0][\"return_%\"]", "real = run(preds, \"FULL\", atr_extreme=ATR_CONF)[0][\"return_%\"]"))
P.append((28, "    sims.append(run(sh, \"FULL\")[0][\"return_%\"])", "    sims.append(run(sh, \"FULL\", atr_extreme=ATR_CONF)[0][\"return_%\"])"))

# --- H4: ledger never overwrites; tamper test on a copy
P.append((29, "    def save(self, path=\"blockchain_ledger.json\"):\n        with open(path, \"w\") as f: json.dump(self.chain, f, indent=2, default=str)",
          "    def save(self, path):\n"
          "        # [AUDIT] explicit, versioned path; refuse to overwrite existing evidence\n"
          "        if os.path.exists(path): raise FileExistsError(path)\n"
          "        os.makedirs(os.path.dirname(path) or \".\", exist_ok=True)\n"
          "        with open(path, \"w\") as f: json.dump(self.chain, f, indent=2, default=str)"))
P.append((29, "m, eq_final, log_final = run(final_preds, \"FULL\", ledger=ledger)",
          "m, eq_final, log_final = run(final_preds, \"FULL\", ledger=ledger, atr_extreme=atr_extreme_before(\"2026-09-30\"))\n"
          "print(\"[AUDIT] role: COMPROMISED window (overlaps 2-year holdout; viewed in earlier runs)\")"))
P.append((29, "ledger.save()\nprint(ledger.is_valid())\nledger.chain[1][\"data\"][\"quantity\"] += 1       # tamper test\nprint(ledger.is_valid())",
          "import copy as _copy\n"
          "LEDGER_PATH = f\"ledgers/notebook_final_window_{pd.Timestamp.utcnow():%Y%m%dT%H%M%SZ}.json\"\n"
          "ledger.save(LEDGER_PATH); print(\"saved\", LEDGER_PATH, ledger.is_valid())\n"
          "_t = Ledger(); _t.chain = _copy.deepcopy(ledger.chain); _t.chain[1][\"data\"][\"quantity\"] += 1   # tamper test on a COPY\n"
          "print(\"tampered copy:\", _t.is_valid(), \"| original still:\", ledger.is_valid())"))

# --- C2: purged generic walk-forward
P.append((32, "    idx = d.index[lookback-1:]; fwd = d[\"fwd_ret\"].values[lookback-1:]\n"
              "    theta_generic = THETA_MULT * np.nanstd(fwd[idx < start])",
          "    idx = d.index[lookback-1:]; fwd = d[\"fwd_ret\"].values[lookback-1:]\n"
          "    nxt = pd.DatetimeIndex(d[\"next_date\"].values[lookback-1:])\n"
          "    theta_generic = THETA_MULT * np.nanstd(fwd[(idx < start) & (nxt < start)])   # [AUDIT] purged"))
P.append((32, "        trn = np.where((idx < fs) & ~np.isnan(fwd))[0]\n"
              "        te  = np.where((idx >= fs) & (idx < fe))[0]\n"
              "        cut = int(len(trn) * 0.85)\n"
              "        sc = RobustScaler().fit(Xw[trn[:cut]])\n"
              "        Xtr, ytr = sc.transform(Xw[trn[:cut]]), y_all[trn[:cut]]",
          "        trn = np.where((idx < fs) & ~np.isnan(fwd) & (nxt < fs))[0]      # [AUDIT] outer purge\n"
          "        te  = np.where((idx >= fs) & (idx < fe))[0]\n"
          "        cut = int(len(trn) * 0.85)\n"
          "        fit = trn[:cut][nxt[trn[:cut]] < idx[trn[cut]]]                  # [AUDIT] inner purge\n"
          "        sc = RobustScaler().fit(Xw[fit])\n"
          "        Xtr, ytr = sc.transform(Xw[fit]), y_all[fit]"))
P.append((33, "for name, mk in SK_MODELS.items():\n    o, theta_generic = walk_forward_generic(FEATURES, sk_model(mk), lookback=BEST_LB, n_seeds=1)",
          "for name, make_fn in SK_MODELS.items():   # [AUDIT] was `mk`, which clobbered the tuned config\n"
          "    o, theta_generic = walk_forward_generic(FEATURES, sk_model(make_fn), lookback=BEST_LB, n_seeds=1)"))
P.append((34, "pre = fwd_all[idx_all < WF_START]; pre = pre[~np.isnan(pre)]",
          "pre = fwd_all[(idx_all < WF_START) & (d[\"next_date\"].values < np.datetime64(WF_START))]; pre = pre[~np.isnan(pre)]   # [AUDIT] purged"))
P.append((36, "L.log_file(\"QNT_improved_with_paper_engine.ipynb\", \"Notebook after tiers 0-2\")",
          "L.log_file(\"QNT_Final_Corrected_Research_AUDITED.ipynb\", \"Notebook after tiers 0-2\")   # [AUDIT] correct file name"))

# --- holdout: inner purge, per-track ATR, explicit role
P.append((43, "cut = int(len(trn) * 0.85)\nif cut < 100",
          "cut = int(len(trn) * 0.85)\n"
          "fit_h = trn[:cut][pd.DatetimeIndex(next_dates[trn[:cut]]) < idx[trn[cut]]]   # [AUDIT] inner purge\n"
          "print(\"[AUDIT] role: COMPROMISED holdout - overlaps the WF confirmation used to choose BEST\")\n"
          "if cut < 100"))
P.append((43, "sc = RobustScaler().fit(Xw[trn[:cut]])\nXtr, ytr = sc.transform(Xw[trn[:cut]]), ytr_all[:cut]",
          "sc = RobustScaler().fit(Xw[fit_h])\nXtr, ytr = sc.transform(Xw[fit_h]), y_all[fit_h]"))
P.append((43, "ATR_EXTREME = d.loc[d.index < TEST_START, \"atr_pct\"].quantile(0.95)",
          "ATR_HOLDOUT = atr_extreme_before(TEST_START)   # [AUDIT] track-local; global ATR_EXTREME untouched"))
P.append((48, "strategy_metrics, strategy_eq, strategy_log = run(\n    pred_df, mode=\"FULL\", fee=FEE, slippage=SLIPPAGE\n)",
          "strategy_metrics, strategy_eq, strategy_log = run(\n    pred_df, mode=\"FULL\", fee=FEE, slippage=SLIPPAGE, atr_extreme=ATR_HOLDOUT\n)"))

# --- 60-obs: frozen config, per-track ATR, aligned buy & hold
P.append((49, "    batch_size=64,\n    verbose=True,\n    tag=\"QNT FINAL 60-DAY\"\n)",
          "    batch_size=64,\n    verbose=True,\n    tag=\"QNT FINAL 60-DAY\",\n"
          "    **FROZEN_MK   # [AUDIT] was build_model defaults (0.3/1e-3/1e-3), inconsistent with the tuned model\n)\n"
          "print(\"[AUDIT] role: COMPROMISED window (inside confirmation + 2-year holdout)\")"))
P.append((49, "results_60, equity_60, log_60 = run(\n    preds_60,\n    mode=\"FULL\"\n)",
          "results_60, equity_60, log_60 = run(\n    preds_60,\n    mode=\"FULL\",\n    atr_extreme=atr_extreme_before(TEST60_START)\n)"))
P.append((49, "bh_60 = buy_hold(preds_60.index)", "bh_60 = buy_hold(equity_60.index)   # [AUDIT] same first fill + valuation dates as the strategy"))
P.append((49, "initial_value = float(bh_60.iloc[0])", "initial_value = float(INITIAL)   # [AUDIT] same base as the strategy"))

# --- advanced WF: purged theta + inner split
P.append((52, "    theta = THETA_MULT * np.nanstd(fwd[idx < start])\n    y_all = np.where(fwd > theta, 2, np.where(fwd < -theta, 0, 1))\n    folds = list(idx[(idx >= start) & (idx < end)][::step])\n    outputs = []",
          "    theta = THETA_MULT * np.nanstd(fwd[(idx < start) & (next_dates < np.datetime64(start))])   # [AUDIT] purged\n"
          "    y_all = np.where(fwd > theta, 2, np.where(fwd < -theta, 0, 1))\n    folds = list(idx[(idx >= start) & (idx < end)][::step])\n    outputs = []"))
P.append((52, "        tr_fit, va = tr[:cut], tr[cut:]",
          "        tr_fit, va = tr[:cut], tr[cut:]\n"
          "        tr_fit = tr_fit[pd.DatetimeIndex(next_dates[tr_fit]) < idx[va[0]]] if len(va) else tr_fit   # [AUDIT] inner purge"))

# --- H5: bundle never deletes, versioned directory, complete metadata
P.append((54, "BUNDLE_DIR = \"model_bundle\"\nos.makedirs(BUNDLE_DIR, exist_ok=True)",
          "BUNDLE_DIR = f\"model_bundle_audited_{pd.Timestamp.utcnow():%Y%m%dT%H%M%SZ}\"   # [AUDIT] versioned; existing model_bundle/ untouched\n"
          "os.makedirs(BUNDLE_DIR, exist_ok=False)"))
P.append((54, "cut = int(len(valid)*0.85)\ntr_idx, va_idx = valid[:cut], valid[cut:]",
          "cut = int(len(valid)*0.85)\ntr_idx, va_idx = valid[:cut], valid[cut:]\n"
          "tr_idx = tr_idx[pd.DatetimeIndex(dep_next[tr_idx]) < dep_idx[va_idx[0]]]   # [AUDIT] inner purge"))
P.append((54, "for old in __import__(\"glob\").glob(os.path.join(BUNDLE_DIR,\"model_*.keras\")): os.remove(old)\n",
          "# [AUDIT] removed: deletion of existing model_*.keras files\n"
          "# NOTE: temperature was fitted on the 85% models; it is applied to models refit on 100% (approximation).\n"))
P.append((54, " \"calibration_rows\":int(len(va_idx))}",
          " \"calibration_rows\":int(len(va_idx)), \"atr_extreme\": atr_extreme_before(d.index[valid[-1]] + pd.Timedelta(days=1)),\n"
          " \"model_cfg\": (model_cfg if \"model_cfg\" in globals() else {}), \"epochs\": DEPLOY_EPOCHS, \"theta_mult\": THETA_MULT,\n"
          " \"data_sha256\": DATA_SHA256, \"tf_version\": tf.__version__, \"note\": \"research bundle; NOT the frozen paper-test bundle\"}"))

# --- experiment: clip AFTER scaling, inner purge for h=3, frozen config
P.append((56, "    windows = make_windows(raw, lookback)\n    return np.clip(windows, -5.0, 5.0)",
          "    return make_windows(raw, lookback)   # [AUDIT] clipping moved after RobustScaler (was clipping raw RSI etc.)"))
P.append((56, "    _fit, _va = _tr[:_cut], _tr[_cut:]",
          "    _fit, _va = _tr[:_cut], _tr[_cut:]\n"
          "    _fit = _fit[pd.DatetimeIndex(next3_dates[_fit]) < idx_exp[_va[0]]] if len(_va) else _fit   # [AUDIT] 3-obs inner purge"))
P.append((56, "    _Xtr = _sc.transform(X_exp[_fit])\n    _Xva = _sc.transform(X_exp[_va])\n    _Xte = _sc.transform(X_exp[_te])",
          "    _Xtr = np.clip(_sc.transform(X_exp[_fit]), -5, 5)\n    _Xva = np.clip(_sc.transform(X_exp[_va]), -5, 5)\n    _Xte = np.clip(_sc.transform(X_exp[_te]), -5, 5)"))
P.append((56, "    _te = np.where(\n        (idx_exp >= _fs)\n        & (idx_exp < _fe)\n        & np.isfinite(z_exp)\n    )[0]",
          "    _te = np.where(\n        (idx_exp >= _fs)\n        & (idx_exp < _fe)\n        & np.isfinite(z_exp)\n"
          "        & (next3_dates < np.datetime64(TRAIN_END))   # [AUDIT] test outcomes must end before the next window\n    )[0]"))

GUARD_TEXT = {
    "pip": "Do not install packages from the notebook; record versions instead (see AUDIT_NOTES.md).",
    "updater": "The updater rewrites the CSV in place. Run qnt_audit/paper_forward.py --update (snapshots first) outside the notebook.",
    "yfinance": "This replaced the CSV data with a live download, making the run irreproducible. The CSV is the single data source.",
}

AUDIT_MD = """## AUDIT NOTICE (2026-11-21)
This is the audited copy of `QNT_Final_Corrected_Research.ipynb`. The original is preserved, with its SHA-256 in `AUDIT_BACKUP_20261121/`.
Changes are marked `[AUDIT]`. See `AUDIT_NOTES.md` and `FINAL_AUDIT_REPORT.md`.
* Every split is purged on explicit label outcome dates (`next_date`): outer folds, the inner 85/15 split, and theta.
* `ATR_EXTREME` is fitted per track on prior history only, and the simulator requires it explicitly.
* There are no package installs, live data swaps, ledger overwrites or bundle deletions.
* The 2-year holdout, the 2026-09-30 window and the 60-obs window are **compromised**: they overlap the confirmation period used for model choice and were viewed earlier.
* The frozen Oct–Nov 2026 paper test lives in `qnt_audit/` (see the last cells)."""

FROZEN_MD = """## Frozen Oct–Nov 2026 paper test (pre-registered; AUDIT_NOTES §4c)
Trained once by `qnt_audit/train_freeze.py` and evaluated by `qnt_audit/paper_forward.py` (no retraining). The cell below only displays the latest report."""
FROZEN_CODE = """from IPython.display import Markdown, display
display(Markdown(open("audit_results/oct_nov_report.md", encoding="utf-8").read()))"""


def main():
    if os.path.exists(DST):
        raise SystemExit(f"{DST} exists; refusing to overwrite")
    nb = json.load(open(SRC, encoding="utf-8"))
    cells = nb["cells"]
    for ci, old, new in P:
        src = "".join(cells[ci]["source"])
        if old is None:
            src = DISABLED.format(why=GUARD_TEXT[new], orig=src.replace("\n", "\n# "))
        else:
            n = src.count(old)
            if n != 1:
                sys.exit(f"Patch failed: cell {ci} expected 1 match, found {n}:\n{old[:120]}")
            src = src.replace(old, new)
        cells[ci]["source"] = src.splitlines(keepends=True)
    if "".join(cells[58]["source"]).count("This notebook has not been executed") != 1:
        sys.exit("cell 58 text changed")
    cells[58]["source"] = ("".join(cells[58]["source"]).replace(
        "- This notebook has not been executed in this environment because the QNT CSV (`QNT_USD_1D_clean_New.csv`) is not among the supplied files. "
        "Run top-to-bottom in the configured Python 3.12 / TensorFlow environment to generate fresh numerical results. Cached outputs from the old notebook are not evidence for the revised cells.",
        "- [AUDIT] Environment actually used: Python 3.14.6 (Anaconda) and TensorFlow 2.22.0rc0. See the execution log in `audit_results/`. "
        "Only outputs produced by the audited execution count as evidence.")).splitlines(keepends=True)
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    md = lambda t: {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}
    code = lambda t: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(keepends=True)}
    cells.insert(0, md(AUDIT_MD))
    cells.extend([md(FROZEN_MD), code(FROZEN_CODE)])
    with open(DST, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Wrote {DST}: {len(cells)} cells, {len(P)} patches applied")


if __name__ == "__main__":
    main()
