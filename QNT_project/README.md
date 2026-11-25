# QNT Paper-Only System

This package is a local **simulation-only** companion to `QNT_improved_with_paper_engine(4).ipynb`.
It does not connect to an exchange, brokerage, wallet, or live order system.

## Important source compatibility

- `qnt_features.py` follows the feature formulas and feature lists in the QNT notebook.
- `qnt_paper_engine.py` follows the notebook's ensemble class order `SELL, HOLD, BUY`, temperature calibration,
  agent scoring, judge filters, virtual initial balance, fees, slippage, ATR sizing, and stop logic.
- The notebook's `blockchain_ledger.json` schema (`index`, `data`, `prev_hash`, `hash`) is handled separately
  from `project_ledger.py` (`timestamp`, `event_type`, `data`, `previous_hash`, `hash`).
- Both chains are validated before appending. Existing files are not reinitialized.
- SQLite is the operational source of truth for current simulated account state.

## Folder layout

Place these files in the same folder as:
- `QNT_USD_1D_clean_New.csv`
- `update_qnt_data.py` (your existing updater)
- `model_bundle/` with `metadata.json`, `scaler.joblib`, and exactly five `model_*.keras` files
- `blockchain_ledger.json` (your existing notebook paper ledger)
- `project_ledger.py` and `project_ledger.json` (if you want project-journal events)

## Setup

In the same Python environment where TensorFlow works:

```powershell
python -m pip install -r requirements.txt
```

Before running:
1. Open your final notebook.
2. Make sure the CSV loader points to the updated `QNT_USD_1D_clean_New.csv`.
3. Rerun the CSV load and all feature-engineering cells.
4. Rerun the deployment-bundle cell at the bottom to rebuild the five-model bundle using the current dataset.
5. In that deployment cell, add `\"atr_extreme\": float(ATR_EXTREME)` to the `metadata` dictionary before saving `metadata.json`.
6. Copy this package beside the CSV, both ledgers, updater and model_bundle folder.

Do not choose a new model by looking at paper-simulation returns. Keep the selected model frozen between deliberate retraining sessions.

## First run

Run in a terminal opened in the project folder:

```powershell
python run_daily.py
```

This creates `qnt_paper.db` and starts from the latest completed candle; it does not replay old history.
The first run needs the existing `blockchain_ledger.json` to be present and valid. If you want to test SQLite
without touching the paper ledger, explicitly use:

```powershell
python run_daily.py --allow-missing-paper-ledger
```

The normal run appends one hash-linked paper decision to `blockchain_ledger.json` per new candle.
If `project_ledger.json` exists and is valid, it also appends a `PAPER_DECISION` event. If it does not exist,
the project-journal append is skipped rather than inventing a genesis date.

## Daily operation

Manual:
```powershell
python run_daily.py --update
```

Dashboard:
```powershell
streamlit run dashboard.py
```

Windows scheduler:
```powershell
powershell -ExecutionPolicy Bypass -File .\install_task.ps1
```

The installer converts 00:15 UTC to the computer's local clock time on installation day.
If the local UTC offset changes seasonally, review the Windows Task Scheduler trigger time.

## Execution timing

A completed candle creates a pending paper decision. The next completed daily candle supplies the next-open
price and low/high information needed to simulate fills and stops. The runner never fabricates an immediate
fill at the decision close.

## Safety and limitations

- The balance is virtual and starts at USD 1,000,000.
- No live orders, API keys, wallet access, or exchange connection are implemented.
- Historical model results do not establish future performance.
- A daily candle close may arrive late from the data provider; wait for the updater to confirm a finalized candle.
- The paper-ledger file is only appended after its full hash chain validates. Back up both JSON ledgers and the SQLite DB.
