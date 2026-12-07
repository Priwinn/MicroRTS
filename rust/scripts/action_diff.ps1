<#
.SYNOPSIS
  Compares `getUnitActions` for every owned unit on every map/UTT version.

.DESCRIPTION
  Compiles the Java core and ActionDump, builds `dump_actions`, then compares the
  ordered action lists. Exits nonzero on the first set of mismatches.
#>
param(
    [int[]]$Versions = @(1, 2, 3),
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Sep = [IO.Path]::PathSeparator
$Classes = Join-Path $Root "rust\target\java-classes"
$JavaCp = "$Classes$Sep$(Join-Path $Root 'lib\*')"
$RustDump = Join-Path $Root "rust\target\release\examples\dump_actions.exe"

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
$tools = @(Join-Path $Root "rust\tools\java\ActionDump.java")
$args = @("-encoding", "UTF-8", "-cp", "$JavaCp$Sep$(Join-Path $Root 'src')", "-d", $Classes) + $coreRelative + $units + $tools
& javac @args
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

if (-not $SkipBuild) {
    Push-Location (Join-Path $Root "rust")
    try {
        cargo build --release --example dump_actions
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    } finally {
        Pop-Location
    }
}

$ErrorActionPreference = "Continue"
$maps = Get-ChildItem (Join-Path $Root "maps") -Recurse -Filter *.xml | ForEach-Object { $_.FullName }
$total = 0
$failed = 0
foreach ($map in $maps) {
    foreach ($version in $Versions) {
        $total++
        $java = & java -cp $JavaCp ActionDump $map $version 1 2>$null | ForEach-Object { ($_ -split ' // ')[0] }
        $rust = & $RustDump $map $version 1 2>$null | ForEach-Object { ($_ -split ' // ')[0] }
        $n = [Math]::Max($java.Count, $rust.Count)
        $diff = -1
        for ($i = 0; $i -lt $n; $i++) {
            $j = if ($i -lt $java.Count) { $java[$i] } else { $null }
            $r = if ($i -lt $rust.Count) { $rust[$i] } else { $null }
            if ($j -cne $r) { $diff = $i; break }
        }
        if ($diff -ge 0) {
            $failed++
            Write-Host "FAIL $([IO.Path]::GetFileName($map)) v$version at line $diff"
            $start = [Math]::Max(0, $diff - 3)
            $end = [Math]::Min($n - 1, $diff + 3)
            for ($i = $start; $i -le $end; $i++) {
                $j = if ($i -lt $java.Count) { $java[$i] } else { "<missing>" }
                $r = if ($i -lt $rust.Count) { $rust[$i] } else { "<missing>" }
                Write-Host "  J: $j"
                Write-Host "  R: $r"
            }
        }
    }
}
Write-Host "action cases: $total, failures: $failed"
if ($failed -gt 0) { exit 1 }
Write-Host "RESULT: PASS"
