# Keeps Windows from idle-sleeping while K-NABD experiments run (no settings are changed:
# it only asks Windows "system required" for this process, like a media player does).
# Stops by itself 10 minutes after the last experiment worker exits. Ctrl+C to stop earlier.
Add-Type -Name Power -Namespace KNabd -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
"@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
$idleSince = $null
Write-Host "Keeping the computer awake while experiments run (Ctrl+C to stop)." -ForegroundColor Cyan
while ($true) {
    [KNabd.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
    $busy = @(Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.CPU -gt 1 }).Count
    if ($busy -gt 0) { $idleSince = $null } elseif (-not $idleSince) { $idleSince = Get-Date }
    $state = if ($busy -gt 0) { "$busy workers running" } else { "no workers" }
    Write-Host ("{0}  awake - {1}" -f (Get-Date -Format "HH:mm:ss"), $state)
    if ($idleSince -and ((Get-Date) - $idleSince).TotalMinutes -ge 10) { break }
    Start-Sleep -Seconds 60
}
[KNabd.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
Write-Host "Experiments finished. Normal sleep behaviour restored." -ForegroundColor Green
