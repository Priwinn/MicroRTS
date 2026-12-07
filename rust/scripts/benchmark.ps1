<#
.SYNOPSIS
  Runs matching Java and Rust engine benchmarks and prints the speedup table.
#>
param(
    [switch]$SkipBuild,
    [switch]$SkipJavaCompile,
    [string]$OutFile = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Sep = [IO.Path]::PathSeparator
$Classes = Join-Path $Root "rust\target\java-classes"
$CargoDir = Join-Path $Root "rust"
$JavaCp = "$Classes$Sep$(Join-Path $Root 'lib\*')"

if (-not $SkipJavaCompile) {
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
}

if (-not $SkipBuild) {
    Push-Location $CargoDir
    try {
        cargo build --release --bin microrts-bench
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    } finally {
        Pop-Location
    }
}

$ErrorActionPreference = "Continue"
Write-Host "== Rust =="
$rustLines = & (Join-Path $Root "rust\target\release\microrts-bench.exe") 2>$null
$rustLines | ForEach-Object { Write-Host $_ }
Write-Host "== Java =="
Push-Location $Root
try {
    $javaLines = & java -cp $JavaCp rts.Bench 2>$null
} finally {
    Pop-Location
}
$javaLines | ForEach-Object { Write-Host $_ }

function Parse-Results([string[]]$Lines) {
    $map = @{}
    foreach ($line in $Lines) {
        if ($line -match '^RESULT\s+(\S+)\s+([0-9.]+)\s+([0-9.]+)') {
            $map[$Matches[1]] = [double]$Matches[2]
        }
    }
    return $map
}

$rust = Parse-Results $rustLines
$java = Parse-Results $javaLines
$order = @(
    "map_load_32x32", "clone", "unit_actions", "observation_full", "observation_partial",
    "step", "match_8x8", "match_32x32", "match_64x64"
)

$rows = @()
foreach ($name in $order) {
    if (-not $rust.ContainsKey($name) -or -not $java.ContainsKey($name)) { continue }
    $r = $rust[$name]
    $j = $java[$name]
    $speedup = $j / $r
    $rows += [PSCustomObject]@{
        Workload = $name
        Java_ns = [Math]::Round($j * 1e9, 1)
        Rust_ns = [Math]::Round($r * 1e9, 1)
        Speedup = [Math]::Round($speedup, 2)
    }
}

$rows | Format-Table -AutoSize
if ($OutFile -ne "") {
    $rows | ConvertTo-Csv -NoTypeInformation | Set-Content $OutFile
    Write-Host "wrote $OutFile"
}
