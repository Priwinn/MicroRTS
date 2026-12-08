<#
.SYNOPSIS
  Runs the Java/Rust differential equivalence suite.

.DESCRIPTION
  Compiles the Java simulation core and the reference drivers, builds the Rust
  examples, then compares deterministic state snapshots and observations for a
  matrix of maps, unit type table versions and conflict policies.

  Examples:
    ./scripts/differential.ps1
    ./scripts/differential.ps1 -Full -Cycles 600
    ./scripts/differential.ps1 -Maps maps/8x8/basesWorkers8x8.xml -Versions 1,3
#>
param(
    [string[]]$Maps = @(),
    [int[]]$Versions = @(1, 2, 3),
    [int[]]$Policies = @(1, 2, 3),
    [long]$Seed = 12345,
    [int]$Cycles = 800,
    [int]$Interval = 100,
    [switch]$Full,
    [switch]$SkipBuild,
    [switch]$SkipInterop,
    [switch]$CheckObservations
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Sep = [IO.Path]::PathSeparator
$Classes = Join-Path $Root "rust\target\java-classes"
$CargoDir = Join-Path $Root "rust"
$RustSim = Join-Path $Root "rust\target\release\examples\sim_dump.exe"
$RustObsExe = Join-Path $Root "rust\target\release\examples\obs_dump.exe"
$RustCli = Join-Path $Root "rust\target\release\microrts.exe"

New-Item -ItemType Directory -Force $Classes | Out-Null

function Invoke-Javac([string[]]$Files) {
    $cp = Join-Path $Root "lib\*"
    $args = @("-encoding", "UTF-8", "-cp", "$cp$Sep$(Join-Path $Root 'src')", "-d", $Classes) + $Files
    & javac @args
    if ($LASTEXITCODE -ne 0) { throw "javac failed" }
}

Write-Host "== compiling Java simulation core =="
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
) | Where-Object { Test-Path (Join-Path $Root $_) } | ForEach-Object { Join-Path $Root $_ }
$units = Get-ChildItem (Join-Path $Root "src\rts\units") -Filter *.java | ForEach-Object { $_.FullName }
Invoke-Javac ($coreRelative + $units)
$tools = Get-ChildItem (Join-Path $Root "rust\tools\java") -Filter *.java | ForEach-Object { $_.FullName }
Invoke-Javac $tools

if (-not $SkipBuild) {
    Write-Host "== building Rust release binaries =="
    Push-Location $CargoDir
    try {
        cargo build --release --examples
        cargo build --release --bin microrts
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    } finally {
        Pop-Location
    }
}

function Resolve-Map([string]$Name) {
    if (Test-Path $Name) { return (Resolve-Path $Name).Path }
    $candidate = Join-Path $Root $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    $candidate = Join-Path (Join-Path $Root "maps") $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    throw "map not found: $Name"
}

if ($Full) {
    $mapFiles = Get-ChildItem (Join-Path $Root "maps") -Recurse -Filter *.xml |
        ForEach-Object { $_.FullName }
} elseif ($Maps.Count -gt 0) {
    # Accept both `-Maps a,b` (when invoked with powershell -File) and
    # `-Maps @('a','b')` (when invoked from another PowerShell script).
    $mapFiles = $Maps | ForEach-Object { $_ -split ',' } |
        Where-Object { $_ } | ForEach-Object { Resolve-Map $_ }
} else {
    $defaults = @(
        "maps\8x8\basesWorkers8x8.xml",
        "maps\8x8\melee8x8Mixed6.xml",
        "maps\melee4x4light2.xml",
        "maps\BWDistantResources32x32.xml",
        "maps\GardenOfWar64x64.xml",
        "maps\EightBasesWorkers16x12.xml",
        "maps\DoubleGame24x24.xml",
        "maps\chambers32x32.xml",
        "maps\barricades24x24.xml",
        "maps\itsNotSafe.xml",
        "maps\NoWhereToRun9x8.xml",
        "maps\letMeOut.xml"
    )
    $mapFiles = $defaults | ForEach-Object {
        $p = Join-Path $Root $_
        if (Test-Path $p) { (Resolve-Path $p).Path } else { Write-Warning "missing default map $_" }
    }
}

function Format-Duration([double]$Seconds) {
    if ($Seconds -lt 60) {
        return ("{0:N1}s" -f $Seconds)
    }
    return ("{0:N0}m{1:N0}s" -f [Math]::Floor($Seconds / 60), ($Seconds % 60))
}

function Compare-Output([string[]]$Expected, [string[]]$Actual) {
    $n = [Math]::Max($Expected.Count, $Actual.Count)
    for ($i = 0; $i -lt $n; $i++) {
        $e = if ($i -lt $Expected.Count) { $Expected[$i] } else { $null }
        $a = if ($i -lt $Actual.Count) { $Actual[$i] } else { $null }
        if ($e -cne $a) { return $i }
    }
    return -1
}

$total = $mapFiles.Count * $Versions.Count * $Policies.Count
$caseIndex = 0
$failed = 0
$failedCases = @()
$matrixStart = Get-Date

# Native programs write diagnostics (including Java's intentional "Inconsistent
# actions" reports) to stderr. Do not turn that into a terminating PowerShell
# error; failures are detected by comparing stdout and by explicit exit codes.
$ErrorActionPreference = "Continue"

Write-Host "== simulation differential matrix =="
foreach ($map in $mapFiles) {
    foreach ($version in $Versions) {
        foreach ($policy in $Policies) {
            $caseIndex++
            $label = "$([IO.Path]::GetFileName($map)) v$version crs$policy"
            $caseStart = Get-Date
            Write-Host ("[{0}/{1}] {2} ... " -f $caseIndex, $total, $label) -NoNewline
            $javaOut = & java -cp "$Classes$Sep$(Join-Path $Root 'lib\*')" rts.SimDump $map $version $policy $Seed $Cycles $Interval 2>$null
            $rustOut = & $RustSim $map $version $policy $Seed $Cycles $Interval 2>$null
            $diff = Compare-Output $javaOut $rustOut
            $caseSeconds = ((Get-Date) - $caseStart).TotalSeconds
            if ($diff -ge 0) {
                $failed++
                $failedCases += $label
                Write-Host ("FAIL ({0:N1}s, first diff line {1})" -f $caseSeconds, $diff)
                $start = [Math]::Max(0, $diff - 5)
                $end = [Math]::Min([Math]::Max($javaOut.Count, $rustOut.Count) - 1, $diff + 5)
                for ($i = $start; $i -le $end; $i++) {
                    $j = if ($i -lt $javaOut.Count) { $javaOut[$i] } else { "<missing>" }
                    $r = if ($i -lt $rustOut.Count) { $rustOut[$i] } else { "<missing>" }
                    Write-Host ("  {0,4} J: {1}" -f $i, $j)
                    Write-Host ("  {0,4} R: {1}" -f $i, $r)
                }
            } else {
                Write-Host ("PASS ({0:N1}s)" -f $caseSeconds)
            }
        }
    }
}
$matrixSeconds = ((Get-Date) - $matrixStart).TotalSeconds
Write-Host ("simulation cases: {0}, failures: {1}, elapsed: {2}" -f
    $total, $failed, (Format-Duration $matrixSeconds))

$obsTotal = 0
$obsFailed = 0
if ($CheckObservations) {
    Write-Host "== observation differential checks =="
    $obsMapCount = [Math]::Min(4, $mapFiles.Count)
    $obsExpected = $obsMapCount * $Versions.Count * $Policies.Count
    $obsIndex = 0
    $obsStart = Get-Date
    foreach ($map in ($mapFiles | Select-Object -First 4)) {
        foreach ($version in $Versions) {
            foreach ($policy in $Policies) {
                $obsIndex++
                $obsLabel = "obs $([IO.Path]::GetFileName($map)) v$version crs$policy"
                Write-Host ("[{0}/{1}] {2} ... " -f $obsIndex, $obsExpected, $obsLabel) -NoNewline
                $javaObs = & java -cp "$Classes$Sep$(Join-Path $Root 'lib\*')" rts.ObsDump $map $version $policy $Seed 300 2>$null
                $rustObs = & $RustObsExe $map $version $policy $Seed 300 2>$null
                $diff = Compare-Output $javaObs $rustObs
                $obsTotal++
                if ($diff -ge 0) {
                    $obsFailed++
                    Write-Host "FAIL (line $diff)"
                } else {
                    Write-Host "PASS"
                }
            }
        }
    }
    $obsSeconds = ((Get-Date) - $obsStart).TotalSeconds
    Write-Host ("observation cases: {0}, failures: {1}, elapsed: {2}" -f
        $obsTotal, $obsFailed, (Format-Duration $obsSeconds))
}

$interopFailed = 0
if (-not $SkipInterop) {
    Write-Host "== serialization / trace interoperability =="
    $tmp = Join-Path $Root "rust\target\interop"
    New-Item -ItemType Directory -Force $tmp | Out-Null
    $interopMap = Resolve-Map "maps\8x8\basesWorkers8x8.xml"

    # Java-authored trace and state, replayed by Rust.
    $javaTrace = Join-Path $tmp "java-trace.xml"
    $javaState = Join-Path $tmp "java-state.json"
    & java -cp "$Classes$Sep$(Join-Path $Root 'lib\*')" rts.MakeTrace $interopMap $javaTrace $javaState 1 1 $Seed 400 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "FAIL MakeTrace"; $interopFailed++ }
    $rustReplay = Join-Path $tmp "rust-replay.json"
    & $RustCli --replay $javaTrace --state-json $rustReplay 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "FAIL Rust trace replay"; $interopFailed++ }
    $cmp = & java -cp "$Classes$Sep$(Join-Path $Root 'lib\*')" StateCompare $javaState $rustReplay 1 2>$null
    if ($LASTEXITCODE -ne 0 -or ($cmp -join "`n") -notmatch "EQUALS true") {
        Write-Host "FAIL Java state vs Rust replay"; $interopFailed++
    }

    # Rust-authored state and trace, read/replayed by Java.
    $rustState = Join-Path $tmp "rust-state.json"
    $rustStateXml = Join-Path $tmp "rust-state.xml"
    $rustTrace = Join-Path $tmp "rust-trace.xml"
    & $RustCli --map $interopMap --max-cycles 300 --seed $Seed --trace $rustTrace --state-json $rustState --state-xml $rustStateXml 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "FAIL Rust trace generation"; $interopFailed++ }
    $read = & java -cp "$Classes$Sep$(Join-Path $Root 'lib\*')" rts.ReadRust $rustState $rustTrace 1 $rustStateXml 2>$null
    if ($LASTEXITCODE -ne 0 -or ($read -join "`n") -notmatch "equalsJson=true") {
        Write-Host "FAIL Java cannot read Rust artifacts"; $interopFailed++
    }
    Write-Host "interop failures: $interopFailed"
}

$allFailures = $failed + $obsFailed + $interopFailed
if ($allFailures -gt 0) {
    Write-Host "RESULT: FAIL ($allFailures)"
    if ($failedCases.Count -gt 0) { Write-Host ("failing: " + ($failedCases -join ", ")) }
    exit 1
}
Write-Host "RESULT: PASS"
