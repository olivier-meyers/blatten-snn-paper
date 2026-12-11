# SNN detection on the extra labelling days, for the given training runs.
# Writes to results/detections_extra/<windows_ts>/<W>/seed<s>/ so the test-day
# results in results/detections/ stay untouched. Reads the cached MiniSEED only.
# Resumes per (day, station, hour), so a re-run picks up where it stopped.
#
# Usage (from the codebase folder):
#   powershell -File scripts\run_extra_days.ps1 models\windows_22_10_2026_1431\W1\seed2 [more seed dirs]
#   powershell -File scripts\run_extra_days.ps1 -Days 2025-09-27 models\...\W1\seed2   (only these days)
param([string] $Days = "2025-09-17,2025-09-27,2025-09-30,2025-10-23",
      [Parameter(ValueFromRemainingArguments = $true)] [string[]] $SeedDirs)

$Days = $Days -split ","
$Py   = "$env:USERPROFILE\miniforge3\envs\tf215\python.exe"
$Root = Split-Path -Parent $PSScriptRoot

foreach ($sd in $SeedDirs) {
    $full = (Resolve-Path (Join-Path $Root $sd)).Path
    $seed = Split-Path -Leaf $full
    $win  = Split-Path -Leaf (Split-Path -Parent $full)
    $ts   = Split-Path -Leaf (Split-Path -Parent (Split-Path -Parent $full))
    $env:RESULTS_DIR_OVERRIDE = Join-Path $Root "results\detections_extra\$ts\$win\$seed"
    foreach ($d in $Days) {
        & $Py -X utf8 (Join-Path $Root "detection\detect.py") $full $d $d
    }
}
