@echo off
rem Scheduled by Windows Task Scheduler ("COST auto ledger"), weekdays 23:30 Morocco time = 22:30 UTC, after the US close.
rem Hypothetical paper decisions only: no broker, no order.
cd /d "%~dp0"
"C:\Users\hp\anaconda3\python.exe" auto_ledger.py run >> "%~dp0auto_ledger_stdout.txt" 2>&1
