# QNT/USD project — archived folder

Everything that belonged to the **QNT/USD (Quant) crypto project** was gathered here on 2026-11-21, so that the main
`Prediction BOT` folder only contains the active **COST (Costco)** project and the shared ledgers.
Files were **moved, not modified or deleted**. The move is recorded in `../project_ledger.json` (step `qnt_folder_consolidation`).

| What | Files |
|---|---|
| Notebooks | `QNT_Final_Corrected_Research*.ipynb`, `QNT_Professional_*.ipynb`, `QNT_Trend_Regime_Model*.ipynb`, `QNT_Integrity_Checks*.ipynb`, `QNT_improved_with_paper_engine.ipynb`, `Sth_is_cooking_QNT_mean_reversion_fixed (1).ipynb` |
| Data & diagnostics | `QNT_USD_1D_clean_New.csv`, `QNT_data_quality_diagnostics.csv`, `QNT_yearly_volume_analysis.csv` |
| Documentation | `QNT_PROJECT_CONTEXT.md`, `QNT_NOTEBOOK_AUDIT_PROMPT.md`, `README.md` (QNT paper-only system) |
| Audit code | `qnt_audit/` (qnt_core, train_freeze, paper_forward, trend model, dashboards, tests) |
| Paper system | `qnt_features.py`, `qnt_paper_engine.py`, `update_qnt_data.py`, `run_daily.py`, `install_task.ps1` |
| Models & paper ledgers | `model_bundle/`, `paper_bundle_frozen_20260930/`, `paper_bundle_trend_regime_20260930/`, `qnt_lightgbm_model.pkl`, `paper_ledger_*.json`, `ledgers/` |
| Outputs & experiments | `audit_results/`, `audit_results_train_log.txt`, `QNT_BACKUP/`, `Kronos-master/`, `lightning_logs/` |

**Not moved (shared or COST):** `../project_ledger.json`, `../project_ledger.py`, `../blockchain_ledger.json` (now COST review decisions only),
`../AUDIT_NOTES.md` (full history incl. the QNT audit §0–§4j), `../CLAUDE.md`, `../AUDIT_BACKUP_20261121/`, `../data_snapshots/`, `../ledger_snapshots/`.

**Dependency note.** The COST pipeline used `qnt_audit/qnt_core.py`; a byte-identical copy (sha256 `ae368d7e…`) now lives in
`../cost_project/qnt_core.py` and COST imports that copy.

**Caution before re-running QNT scripts from here:** several scripts locate files relative to their own folder or the old root
(e.g. the project ledger). Check their paths first so they do not create a second `project_ledger.json` inside this folder.
The QNT archive copy of the old 49-block QNT blockchain is in `../AUDIT_BACKUP_20261121/blockchain_ledger.json`.
