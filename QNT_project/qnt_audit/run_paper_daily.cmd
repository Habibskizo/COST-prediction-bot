@echo off
REM PAPER-ONLY daily step (no exchange connection). Same steps as run_paper_daily.ps1.
cd /d "%~dp0.."
if not exist audit_results mkdir audit_results
set LOG=audit_results\paper_daily.log
set PY=C:\Users\hp\anaconda3\python.exe
set JUP=C:\Users\hp\anaconda3\Scripts\jupyter-nbconvert.exe
echo ===== %date% %time% ===== >> "%LOG%"
"%PY%" -I qnt_audit\paper_forward.py --update >> "%LOG%" 2>&1 || (echo paper_forward FAILED >> "%LOG%" & exit /b 1)
"%JUP%" --to notebook --execute --ExecutePreprocessor.timeout=1800 --output-dir audit_results --output QNT_Trend_Regime_Model_latest.ipynb QNT_Trend_Regime_Model.ipynb >> "%LOG%" 2>&1 || (echo trend notebook FAILED >> "%LOG%" & exit /b 1)
"%PY%" -I qnt_audit\trend_ledger_sync.py >> "%LOG%" 2>&1 || (echo trend ledger FAILED >> "%LOG%" & exit /b 1)
echo OK >> "%LOG%"
