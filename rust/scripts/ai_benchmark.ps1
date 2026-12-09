<#
.SYNOPSIS
  Java-vs-Rust performance benchmark for ported controllers.

.DESCRIPTION
  Runs mirror matches with the same AI on both sides and sums the per-action
  `TIME` lines emitted by the Java and Rust dump drivers. `fixed` mode measures
  deterministic/fixed-computation controllers. `time50` mode forces a 50 ms
  per-cycle budget on time-scaling controllers and compares the reported
  iterations/runs per cycle.

  Java is warmed with one discarded match because JIT warmup otherwise makes
  the first measured match unrepresentative. Rust is warmed too for symmetry.
  `-AhtnPlayoutLookahead` overrides AHTN's playout horizon (0 disables the
  playout and measures the planner alone).

.EXAMPLE
  ./scripts/ai_benchmark.ps1 -Mode fixed
  ./scripts/ai_benchmark.ps1 -Mode time50 -Cycles 30
#>
param(
    [ValidateSet("fixed", "time50")]
    [string]$Mode = "fixed",
    [string[]]$Maps = @(),
    [string[]]$Ai = @(),
    [string[]]$ExcludeAi = @(),
    [int]$Cycles = 0,
    [int]$Seed = 12345,
    [int]$Warmup = 1,
    [int]$TimeoutSec = 300,
    [int]$AhtnPlayoutLookahead = -1,
    [string]$OutFile = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Sep = [IO.Path]::PathSeparator
$Classes = Join-Path $Root "rust\target\java-classes"
$JavaCp = "$Classes$Sep$(Join-Path $Root 'lib\*')$Sep$(Join-Path $Root 'lib\bots\*')"
$RustDump = Join-Path $Root "rust\target\release\examples\ai_dump.exe"

if (-not $SkipBuild) {
    # Reuse the equivalence harness's Java/Rust build path.
    & (Join-Path $PSScriptRoot "ai_equivalence.ps1") -Mode fast `
        -Ai @("ai.PassiveAI") -Opponents @("ai.PassiveAI") `
        -Maps @("maps/8x8/basesWorkers8x8.xml") -Cycles 1 -ActionInterval 1 `
        -StateInterval 1 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "build through ai_equivalence.ps1 failed" }
}
if (-not (Test-Path $RustDump)) { throw "missing $RustDump" }

function Resolve-Map([string]$Name) {
    if (Test-Path $Name) { return (Resolve-Path $Name).Path }
    $candidate = Join-Path $Root $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    $candidate = Join-Path (Join-Path $Root "maps") $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    throw "map not found: $Name"
}

$fixedAis = @(
    "ai.abstraction.WorkerRush",
    "ai.abstraction.LightRush",
    "ai.abstraction.HeavyRush",
    "ai.abstraction.RangedRush",
    "ai.abstraction.WorkerDefense",
    "ai.abstraction.LightDefense",
    "ai.abstraction.HeavyDefense",
    "ai.abstraction.RangedDefense",
    "ai.abstraction.WorkerRushPlusPlus",
    "ai.abstraction.cRush.CRush_V1",
    "ai.abstraction.cRush.CRush_V2",
    "ai.abstraction.partialobservability.POWorkerRush",
    "ai.abstraction.partialobservability.POLightRush",
    "ai.abstraction.partialobservability.POHeavyRush",
    "ai.abstraction.partialobservability.PORangedRush",
    "ai.abstraction.EconomyRush",
    "ai.abstraction.SimpleEconomyRush",
    "ai.abstraction.EconomyMilitaryRush",
    "ai.abstraction.EconomyRushBurster",
    "ai.abstraction.EMRDeterministico",
    "ai.portfolio.portfoliogreedysearch.PGSAI",
    "ai.minimax.RTMiniMax.RTMinimax",
    "ai.minimax.RTMiniMax.IDRTMinimax",
    "ai.minimax.ABCD.ABCD",
    "ai.minimax.ABCD.IDABCD",
    "ai.ahtn.AHTNAI",
    "ai.puppet.PuppetNoPlan",
    "ai.coac.CoacAI",
    "mayariBot.mayari"
)

$timeAis = @(
    "ai.mcts.uct.UCT",
    "ai.mcts.uct.UCTFirstPlayUrgency",
    "ai.mcts.uct.DownsamplingUCT",
    "ai.mcts.uct.UCTUnitActions",
    "ai.mcts.naivemcts.NaiveMCTS",
    "ai.mcts.naivemcts.TwoPhaseNaiveMCTS",
    "ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode",
    "ai.mcts.informedmcts.InformedNaiveMCTS",
    "ai.mcts.believestatemcts.BS1_NaiveMCTS",
    "ai.mcts.believestatemcts.BS2_NaiveMCTS",
    "ai.mcts.believastatemcts.BS3_NaiveMCTS",
    "ai.mcts.mlps.MLPSMCTS",
    "ai.ahtn.AHTNAI",
    "ai.puppet.PuppetNoPlan",
    "ai.minimax.ABCD.IDABCD",
    "ai.montecarlo.MonteCarlo"
)
# Accept the correctly spelled registry name too.
$timeAis = $timeAis | ForEach-Object { $_ -replace 'believas', 'believes' }

if ($Maps.Count -eq 0) {
    $Maps = switch ($Mode) {
        "fixed" { @("maps/8x8/basesWorkers8x8.xml", "maps/melee14x12Mixed18.xml") }
        "time50" { @("maps/8x8/basesWorkers8x8.xml", "maps/melee14x12Mixed18.xml") }
    }
}
$mapFiles = $Maps | ForEach-Object { Resolve-Map $_ }

if ($Cycles -eq 0) {
    $Cycles = switch ($Mode) { "fixed" { 30 } "time50" { 20 } }
}

$previous = @{
    AI_TIME_BUDGET_MS = $env:AI_TIME_BUDGET_MS
    AI_AHTN_ITERATIONS = $env:AI_AHTN_ITERATIONS
    AI_AHTN_PLAYOUT_LOOKAHEAD = $env:AI_AHTN_PLAYOUT_LOOKAHEAD
    AI_PUPPET_ITERATIONS = $env:AI_PUPPET_ITERATIONS
    AI_PUPPET_PLAN_PLAYOUTS = $env:AI_PUPPET_PLAN_PLAYOUTS
    AI_MINIMAX_LOOKAHEAD = $env:AI_MINIMAX_LOOKAHEAD
    AI_MINIMAX_ITERATIONS = $env:AI_MINIMAX_ITERATIONS
    AI_MINIMAX_ABCD_DEPTH = $env:AI_MINIMAX_ABCD_DEPTH
    AI_MINIMAX_ABCD_PLAYOUT = $env:AI_MINIMAX_ABCD_PLAYOUT
    AI_IDRTMINIMAX_HORIZON = $env:AI_IDRTMINIMAX_HORIZON
    AI_PGS_ITERATIONS = $env:AI_PGS_ITERATIONS
    AI_PGS_LOOKAHEAD = $env:AI_PGS_LOOKAHEAD
    AI_PGS_I = $env:AI_PGS_I
    AI_PGS_R = $env:AI_PGS_R
    AI_ISOLATE_UNIT_IDS = $env:AI_ISOLATE_UNIT_IDS
    AI_TIMING = $env:AI_TIMING
    AI_STATS = $env:AI_STATS
}

try {
    $env:AI_ISOLATE_UNIT_IDS = "1"
    $env:AI_TIMING = "1"
    $env:AI_STATS = "1"
    if ($AhtnPlayoutLookahead -ge 0) {
        $env:AI_AHTN_PLAYOUT_LOOKAHEAD = "$AhtnPlayoutLookahead"
    } else {
        Remove-Item Env:\AI_AHTN_PLAYOUT_LOOKAHEAD -ErrorAction SilentlyContinue
    }

    if ($Mode -eq "fixed") {
        Remove-Item Env:\AI_TIME_BUDGET_MS -ErrorAction SilentlyContinue
        $env:AI_AHTN_ITERATIONS = "100"
        $env:AI_PUPPET_ITERATIONS = "1000"
        $env:AI_PUPPET_PLAN_PLAYOUTS = "1000"
        $env:AI_MINIMAX_LOOKAHEAD = "4"
        $env:AI_MINIMAX_ITERATIONS = "50"
        $env:AI_MINIMAX_ABCD_DEPTH = "2"
        $env:AI_MINIMAX_ABCD_PLAYOUT = "20"
        $env:AI_IDRTMINIMAX_HORIZON = "16"
        $env:AI_PGS_ITERATIONS = "20"
        $env:AI_PGS_LOOKAHEAD = "5"
        $env:AI_PGS_I = "1"
        $env:AI_PGS_R = "0"
        $ais = $fixedAis
    } else {
        Remove-Item Env:\AI_AHTN_ITERATIONS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PUPPET_ITERATIONS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PUPPET_PLAN_PLAYOUTS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_LOOKAHEAD -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_ITERATIONS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_ABCD_DEPTH -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_ABCD_PLAYOUT -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_IDRTMINIMAX_HORIZON -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_TIME_BUDGET_MS -ErrorAction SilentlyContinue
        $env:AI_TIME_BUDGET_MS = "50"
        $ais = $timeAis
    }
    if ($Ai.Count -gt 0) {
        $ais = $Ai
    }
    if ($ExcludeAi.Count -gt 0) {
        $ais = @($ais | Where-Object { $ExcludeAi -notcontains $_ })
    }

    function Invoke-Dump([string]$exe, [string[]]$arguments) {
        $stdout = [IO.Path]::GetTempFileName()
        $stderr = [IO.Path]::GetTempFileName()
        try {
            $quoted = ($arguments | ForEach-Object { '"' + ($_ -replace '"', '\"') + '"' }) -join ' '
            $file = if ($exe -eq "java") { "java" } else { $exe }
            $argLine = if ($exe -eq "java") {
                "-cp `"$JavaCp`" AiDump $quoted"
            } else {
                $quoted
            }
            $process = Start-Process -FilePath $file -ArgumentList $argLine `
                -PassThru -NoNewWindow `
                -RedirectStandardOutput $stdout -RedirectStandardError $stderr
            if (-not $process.WaitForExit($TimeoutSec * 1000)) {
                $process.Kill()
                throw "timeout after ${TimeoutSec}s: $exe $($arguments -join ' ')"
            }
            return Get-Content $stdout
        } finally {
            Remove-Item $stdout, $stderr -Force -ErrorAction SilentlyContinue
        }
    }

    function Get-Timing([string[]]$lines) {
        $values = @()
        foreach ($line in $lines) {
            if ($line -match '^TIME\s+\d+\s+[01]\s+([0-9.]+)') {
                $values += [double]$Matches[1]
            }
        }
        return [pscustomobject]@{
            Count = $values.Count
            TotalMs = ($values | Measure-Object -Sum).Sum
            MeanMs = if ($values.Count -gt 0) { ($values | Measure-Object -Average).Average } else { 0 }
        }
    }

    function Get-RunsPerCycle([string[]]$lines) {
        $values = @()
        foreach ($line in $lines) {
            if ($line -match 'runs per cycle:\s*([0-9.]+)') {
                $values += [double]$Matches[1]
            }
        }
        if ($values.Count -eq 0) { return $null }
        return ($values | Measure-Object -Average).Average
    }

    $rows = @()
    $index = 0
    $total = $ais.Count * $mapFiles.Count
    # Note: `$ai` would collide with the `[string[]]$Ai` parameter
    # (PowerShell variables are case-insensitive), so use a distinct name.
    foreach ($aiName in $ais) {
        foreach ($map in $mapFiles) {
            $index++
            $label = "$aiName $([IO.Path]::GetFileName($map))"
            Write-Host ("[{0}/{1}] {2} ..." -f $index, $total, $label) -NoNewline
            $dumpArgs = @($map, "1", "1", "$Seed", "$Cycles", "1", "50", $aiName, $aiName)
            for ($w = 0; $w -lt $Warmup; $w++) {
                Invoke-Dump "java" $dumpArgs | Out-Null
                Invoke-Dump $RustDump $dumpArgs | Out-Null
            }
            $javaLines = Invoke-Dump "java" $dumpArgs
            $rustLines = Invoke-Dump $RustDump $dumpArgs
            $java = Get-Timing $javaLines
            $rust = Get-Timing $rustLines
            $row = [pscustomobject]@{
                Mode = $Mode
                AI = $aiName
                Map = [IO.Path]::GetFileName($map)
                Cycles = $Cycles
                JavaAiMs = [Math]::Round($java.TotalMs, 1)
                RustAiMs = [Math]::Round($rust.TotalMs, 1)
                Speedup = if ($rust.TotalMs -gt 0) { [Math]::Round($java.TotalMs / $rust.TotalMs, 2) } else { $null }
                JavaMsPerAction = [Math]::Round($java.MeanMs, 2)
                RustMsPerAction = [Math]::Round($rust.MeanMs, 2)
                JavaRunsPerCycle = $null
                RustRunsPerCycle = $null
                RunsRatio = $null
            }
            if ($Mode -eq "time50") {
                $jr = Get-RunsPerCycle $javaLines
                $rr = Get-RunsPerCycle $rustLines
                $row.JavaRunsPerCycle = if ($null -ne $jr) { [Math]::Round($jr, 1) } else { $null }
                $row.RustRunsPerCycle = if ($null -ne $rr) { [Math]::Round($rr, 1) } else { $null }
                if ($null -ne $jr -and $jr -gt 0 -and $null -ne $rr) {
                    $row.RunsRatio = [Math]::Round($rr / $jr, 2)
                }
            }
            $rows += $row
            $suffix = if ($Mode -eq "time50" -and $null -ne $row.RunsRatio) {
                " runs/cycle {0:N0} -> {1:N0} ({2:N2}x), AI {3:N1}ms -> {4:N1}ms" -f
                    $row.JavaRunsPerCycle, $row.RustRunsPerCycle, $row.RunsRatio,
                    $row.JavaAiMs, $row.RustAiMs
            } else {
                " AI {0:N1}ms -> {1:N1}ms ({2:N2}x)" -f $row.JavaAiMs, $row.RustAiMs, $row.Speedup
            }
            Write-Host "PASS$suffix"
        }
    }

    ($rows | Format-Table -AutoSize | Out-String) | Write-Host
    if ($OutFile -ne "") {
        $rows | Export-Csv -NoTypeInformation $OutFile
        Write-Host "wrote $OutFile"
    }
} finally {
    foreach ($name in $previous.Keys) {
        $value = $previous[$name]
        if ($null -eq $value) {
            Remove-Item "Env:\$name" -ErrorAction SilentlyContinue
        } else {
            Set-Item "Env:\$name" $value
        }
    }
}
