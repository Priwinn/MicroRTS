<#
.SYNOPSIS
  Runs the common Java/Rust environment benchmark used for cross-branch
  comparisons. Both sides use the same splitmix action policy and state digest.
#>
param(
    [switch]$SkipBuild,
    [string]$Map = "maps/BWDistantResources32x32.xml",
    [int]$Frames = 100000,
    [int]$Warmup = 20000,
    [int]$Repeats = 5,
    [long]$Seed = 12345
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Sep = [IO.Path]::PathSeparator
$Classes = Join-Path $Root "rust\target\java-classes"
$CargoDir = Join-Path $Root "rust"
$JavaCp = "$Classes$Sep$(Join-Path $Root 'lib\*')"
$RustBin = Join-Path $Root "rust\target\release\common_bench.exe"

if (-not $SkipBuild) {
    New-Item -ItemType Directory -Force $Classes | Out-Null
    $coreRelative = @(
        "src\util\Pair.java",
        "src\util\XMLWriter.java",
        "src\rts\GameState.java",
        "src\rts\PartiallyObservableGameState.java",
        "src\rts\PhysicalGameState.java",
        "src\rts\Player.java",
        "src\rts\PlayerAction.java",
        "src\rts\PlayerActionGenerator.java",
        "src\rts\ResourceUsage.java",
        "src\rts\Trace.java",
        "src\rts\TraceEntry.java",
        "src\rts\UnitAction.java",
        "src\rts\UnitActionAssignment.java"
    ) | ForEach-Object { Join-Path $Root $_ }
    $units = Get-ChildItem (Join-Path $Root "src\rts\units") -Filter *.java | ForEach-Object { $_.FullName }
    $tools = Get-ChildItem (Join-Path $Root "rust\tools\java") -Filter *.java | ForEach-Object { $_.FullName }
    $args = @("-encoding", "UTF-8", "-cp", "$JavaCp$Sep$(Join-Path $Root 'src')", "-d", $Classes) + $coreRelative + $units + $tools
    & javac @args
    if ($LASTEXITCODE -ne 0) { throw "javac failed" }

    Push-Location $CargoDir
    try {
        cargo build --release --bin common_bench
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    } finally {
        Pop-Location
    }
}

function Run-Both([string[]]$BenchArgs, [string]$Label) {
    Write-Host "== $Label =="
    Push-Location $Root
    try {
        $java = & java -Xms1g -Xmx1g -cp $JavaCp CommonBench @BenchArgs 2>$null
        $rust = & $RustBin @BenchArgs
    } finally {
        Pop-Location
    }
    $java | ForEach-Object { Write-Host "java $($_)" }
    $rust | ForEach-Object { Write-Host "rust $($_)" }
}

Run-Both @("step", $Map, "$Frames", "$Warmup", "$Repeats", "$Seed") "step $Map"
Run-Both @("noop", $Map, "$Frames", "$Warmup", "$Repeats", "$Seed") "noop $Map"
Run-Both @("map_load", $Map) "map_load $Map"
Run-Both @("clone", $Map) "clone $Map"
Run-Both @("unit_actions", $Map) "unit_actions $Map"
Run-Both @("observation_full", $Map) "observation_full $Map"
Run-Both @("observation_partial", $Map) "observation_partial $Map"
