# PAPER-ONLY daily step for the frozen Oct-Nov 2026 test. No exchange connection.
# Runs after the UTC daily candle closes (scheduled task "QNT-Frozen-Paper-Daily"), or manually:
#   powershell -ExecutionPolicy Bypass -File .\qnt_audit\run_paper_daily.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "C:\Users\hp\anaconda3\python.exe"
$jup = "C:\Users\hp\anaconda3\Scripts\jupyter-nbconvert.exe"
New-Item -ItemType Directory -Force -Path audit_results | Out-Null
$log = "audit_results\paper_daily_$(Get-Date -Format yyyyMMdd_HHmmss).log"
Start-Transcript -Path $log | Out-Null
try {
    # 1) snapshot + update data, replay frozen MLP, append its ledger, write report
    & $py -I qnt_audit\paper_forward.py --update
    if ($LASTEXITCODE -ne 0) { throw "paper_forward failed ($LASTEXITCODE)" }
    # 2) replay the frozen trend-regime model (same frozen spec; checks bundle unchanged)
    & $jup --to notebook --execute --ExecutePreprocessor.timeout=1800 --output-dir audit_results --output QNT_Trend_Regime_Model_latest.ipynb QNT_Trend_Regime_Model.ipynb
    if ($LASTEXITCODE -ne 0) { throw "trend notebook failed ($LASTEXITCODE)" }
    # 3) append its decisions to its own hash-linked ledger
    & $py -I qnt_audit\trend_ledger_sync.py
    if ($LASTEXITCODE -ne 0) { throw "trend ledger sync failed ($LASTEXITCODE)" }
    Write-Host "OK. Dashboard: streamlit run qnt_audit\dashboard_paper.py"
} finally {
    Stop-Transcript | Out-Null
}
