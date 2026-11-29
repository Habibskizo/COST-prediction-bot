# Installs the automatic refresh (run once, as yourself, no admin needed):
#   powershell -NoProfile -ExecutionPolicy Bypass -File cost_project\install_auto_refresh.ps1
#
# 1. Scheduled task "COST auto refresh" (hidden, every hour + at logon): runs auto_refresh.py, which does
#    `git pull` and, only if GitHub brought a new forward run or ledger block, re-runs COST_Research_Pipeline.ipynb,
#    rebuilds cost_project\presentation\COST_Prediction_Bot.pptx and checks the dashboard.
# 2. Git hook .git\hooks\post-merge: any other pull (the 23:30 mirror job, or a manual `git pull`) starts the same
#    refresh in the background immediately.
# It never writes blockchain_ledger.json, never commits, never pushes.
# Uninstall:  Unregister-ScheduledTask -TaskName "COST auto refresh" -Confirm:$false ; Remove-Item .git\hooks\post-merge

$py    = "C:\Users\hp\anaconda3\pythonw.exe"
$job   = Join-Path $PSScriptRoot "auto_refresh.py"
$root  = Split-Path $PSScriptRoot -Parent

$act   = New-ScheduledTaskAction -Execute $py -Argument "`"$job`"" -WorkingDirectory $PSScriptRoot
$hour  = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes(5) -RepetitionInterval (New-TimeSpan -Hours 1)
$logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$set   = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
         -ExecutionTimeLimit (New-TimeSpan -Hours 5) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "COST auto refresh" -Action $act -Trigger @($hour, $logon) -Settings $set `
    -Description "Pull GitHub; after a new cloud ledger commit re-run the notebook, rebuild the deck, check the dashboard. Never writes the ledger, never commits." `
    -Force | Out-Null

$hook = @'
#!/bin/sh
# COST project: after a pull that brought commits, refresh notebook + deck + dashboard check (hidden, background).
"/c/Users/hp/anaconda3/pythonw.exe" "$(git rev-parse --show-toplevel)/cost_project/auto_refresh.py" --no-pull >/dev/null 2>&1 &
exit 0
'@
[IO.File]::WriteAllText((Join-Path $root ".git\hooks\post-merge"), $hook.Replace("`r`n", "`n"))

Get-ScheduledTask -TaskName "COST auto refresh" | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
Write-Host "Git hook installed: $(Join-Path $root '.git\hooks\post-merge')"
