# Live view of a running K-NABD experiment: progress lines + worker processes.
# Usage: .\tools\watch_progress.ps1 <path-to-experiment-output-log>    (Ctrl+C to stop)
param([string]$Log)

while ($true) {
    Clear-Host
    Write-Host "K-NABD Brain - live experiment view   (Ctrl+C to stop)" -ForegroundColor Cyan
    Write-Host ("Time now: " + (Get-Date -Format "HH:mm:ss"))
    if ($Log -and (Test-Path $Log)) {
        Write-Host "`n--- Progress (finished runs / total, seconds since start) ---" -ForegroundColor Yellow
        Get-Content $Log -Tail 25
    }
    $workers = @(Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.CPU -gt 1 })
    Write-Host ("`n--- Brain simulations running in parallel: " + $workers.Count + " ---") -ForegroundColor Yellow
    foreach ($p in ($workers | Sort-Object Id)) {
        "  worker {0,6}   CPU used {1,7:N0} s" -f $p.Id, $p.CPU
    }
    Start-Sleep -Seconds 5
}
