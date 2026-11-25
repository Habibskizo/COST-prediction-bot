$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = (Get-Command python -ErrorAction Stop).Source

$UtcTomorrow = [DateTime]::SpecifyKind(([DateTime]::UtcNow.Date.AddDays(1).AddMinutes(15)), [DateTimeKind]::Utc)
$LocalRunTime = [TimeZoneInfo]::ConvertTimeFromUtc($UtcTomorrow, [TimeZoneInfo]::Local)
$At = $LocalRunTime.TimeOfDay

$Action = New-ScheduledTaskAction -Execute $Python -Argument "`"$ProjectDir\run_daily.py`" --update" -WorkingDirectory $ProjectDir
$Trigger = New-ScheduledTaskTrigger -Daily -At $At
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2)

Register-ScheduledTask -TaskName "QNT-Paper-Only-Daily" -Action $Action -Trigger $Trigger -Settings $Settings -Description "Updates QNT data and runs the local paper-only simulation after the UTC daily candle close." -Force

Write-Host "Scheduled task created: QNT-Paper-Only-Daily"
Write-Host ("Local trigger time {0}; calculated from 00:15 UTC on installation date." -f $LocalRunTime.ToString("HH:mm"))
Write-Host "If your local UTC offset changes seasonally, review the trigger time."
