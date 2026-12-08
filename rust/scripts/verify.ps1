<#
.SYNOPSIS
  Whole-port verification profiles: fast, standard, full.

.DESCRIPTION
  fast     Core unit tests, a 2-map/1-version engine differential, and one
           representative deterministic AI per family for a short run.
  standard Core tests, the default engine differential, and all deterministic
           ported AIs on two maps and two seeds.
  full     Core tests, the 140-map engine differential plus observations and
           interop, and the full AI matrix (random families smoke-checked).

  The profiles are cumulative: fast is a subset of standard, which is a subset
  of full. Use -SkipBuild when Java/Rust binaries are already compiled.
#>
param(
    [ValidateSet("fast", "standard", "full")]
    [string]$Mode = "fast",
    [switch]$SkipBuild,
    [switch]$NoAi,
    [switch]$NoCore
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$CargoDir = Join-Path $Root "rust"

function Format-Duration([double]$Seconds) {
    if ($Seconds -lt 60) {
        return ("{0:N1}s" -f $Seconds)
    }
    return ("{0:N0}m{1:N0}s" -f [Math]::Floor($Seconds / 60), ($Seconds % 60))
}

$totalStart = Get-Date
$cargoStart = Get-Date
Push-Location $CargoDir
try {
    Write-Host "== cargo test ($Mode) =="
    $previousEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    if ($Mode -eq "fast") {
        cargo test --release --lib 2>&1 | Write-Host
        $cargoExit = $LASTEXITCODE
        if ($cargoExit -eq 0) {
            cargo test --release --test ai_core --test ai_strategies --test ai_ahtn --test ai_puppet 2>&1 | Write-Host
            $cargoExit = $LASTEXITCODE
        }
    } else {
        cargo test --release 2>&1 | Write-Host
        $cargoExit = $LASTEXITCODE
    }
    $ErrorActionPreference = $previousEap
    if ($cargoExit -ne 0) { throw "cargo test failed" }
} finally {
    Pop-Location
}
Write-Host ("cargo test: {0}" -f (Format-Duration ((Get-Date) - $cargoStart).TotalSeconds))

if (-not $NoCore) {
    Write-Host "== engine differential ($Mode) =="
    $coreStart = Get-Date
    if ($Mode -eq "fast") {
        powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "differential.ps1") `
            -Maps "maps\8x8\basesWorkers8x8.xml,maps\melee14x12Mixed18.xml" `
            -Versions 1 -Policies 1 -Cycles 100 -Interval 50 -SkipInterop -SkipBuild
    } elseif ($Mode -eq "standard") {
        powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "differential.ps1") -SkipBuild
    } else {
        powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "differential.ps1") `
            -Full -CheckObservations -SkipBuild
    }
    if ($LASTEXITCODE -ne 0) { throw "engine differential failed" }
    Write-Host ("engine differential: {0}" -f (Format-Duration ((Get-Date) - $coreStart).TotalSeconds))
}

if (-not $NoAi) {
    Write-Host "== AI equivalence ($Mode) =="
    $aiStart = Get-Date
    $psArgs = @("-ExecutionPolicy", "Bypass", "-File", (Join-Path $PSScriptRoot "ai_equivalence.ps1"), "-Mode", $Mode)
    if ($SkipBuild) { $psArgs += "-SkipBuild" }
    if ($Mode -eq "full") { $psArgs += "-IncludeRandom" }
    powershell @psArgs
    if ($LASTEXITCODE -ne 0) { throw "AI equivalence failed" }
    Write-Host ("AI equivalence: {0}" -f (Format-Duration ((Get-Date) - $aiStart).TotalSeconds))
}

Write-Host ("RESULT: PASS ($Mode) after {0}" -f (Format-Duration ((Get-Date) - $totalStart).TotalSeconds))
