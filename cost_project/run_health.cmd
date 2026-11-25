@echo off
rem Scheduled task "COST auto ledger health": daily 09:00 + 5 min after logon.
rem Re-runs a missed night, commits/pushes anything not on GitHub, alerts (Windows toast + GitHub issue) on problems.
cd /d "%~dp0"
"C:\Users\hp\anaconda3\python.exe" auto_ledger.py health >> "%~dp0auto_ledger_stdout.txt" 2>&1
