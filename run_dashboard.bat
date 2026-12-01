@echo off
rem Launch the COST dashboard (read-only) and open it in the browser.
rem Double-click this file. Close this window (or press Ctrl+C) to stop the dashboard.

cd /d "%~dp0"

set "PY=C:\Users\hp\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"

echo Starting dashboard at http://localhost:8501 ...
"%PY%" -m streamlit run dashboard.py --server.address localhost --server.port 8501

if errorlevel 1 (
    echo.
    echo The dashboard stopped with an error. See the message above.
    pause
)
