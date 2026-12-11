# Continuous catalogue 13 Aug - 31 Dec 2025 (outline 5.3), as in the thesis: one model per window
# (seed1 of W1/W2/W3, fixed in advance; the seed spread is reported on the test days) + STA/LTA.
# Output goes to results/catalogue/<run>/ (not results/detections/, which holds the test-day runs);
# the console output is also copied to results/catalogue/logs/<run>.log.
# The first run fills data/continuous_cache from EIDA; the rest read it. Re-running resumes.
#
# Usage   powershell -ExecutionPolicy Bypass -File scripts\run_catalogue.ps1
# Keeps Windows from idling to sleep while it runs (closing the lid still sleeps).

$root  = Split-Path -Parent $PSScriptRoot
$py    = Join-Path $env:USERPROFILE "miniforge3\envs\tf215\python.exe"
$start = "2025-08-13"
$end   = "2025-12-31"
$out   = Join-Path $root "results\catalogue"
$logs  = Join-Path $out "logs"
New-Item -ItemType Directory -Force $logs | Out-Null

Add-Type -Namespace Win32 -Name Power -MemberDefinition `
    '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED (0x80000001)

# W2 first: it fills the cache and is the "two weeks" answer
$runs = "windows_22_10_2026_1159\W2\seed1", "stalta", "windows_22_10_2026_1159\W3\seed1", "windows_22_10_2026_1159\W1\seed1"
$env:PYTHONUNBUFFERED = "1"
foreach ($name in $runs) {
    if ($name -eq "stalta") { $arg = "--stalta" } else { $arg = Join-Path $root "models\$name" }
    $env:RESULTS_DIR_OVERRIDE = Join-Path $out $name
    $log = Join-Path $logs (($name -replace '\\', '_') + ".log")
    Write-Host "`n=== $(Get-Date -Format s)  start $name ==="
    & $py (Join-Path $root "detection\detect.py") $arg $start $end | Tee-Object -FilePath $log -Append
    Write-Host "=== $(Get-Date -Format s)  end   $name  exit $LASTEXITCODE ==="
}
[Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null   # ES_CONTINUOUS: back to normal
