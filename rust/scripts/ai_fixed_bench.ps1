<#
.SYNOPSIS
  Rust-only fixed-vs-faithful AI performance benchmark.

.DESCRIPTION
  Runs mirror matches (the same controller drives both players) with identical
  fixed-work settings for each faithful controller and its `*Fixed` counterpart.
  For every decision the dump driver prints a `TIME <cycle> <player> <ms>` line;
  the script sums those lines and divides by the number of decisions. This
  isolates controller cost from engine stepping and process startup.

  Both variants of a pair use the same profile (iteration budgets, map, seed,
  cycle cap), so the comparison measures the cost of the corrected logic, not a
  different amount of search.

.EXAMPLE
  ./scripts/ai_fixed_bench.ps1 -Cycles 4000 -Repeats 1

.EXAMPLE
  ./scripts/ai_fixed_bench.ps1 -Filter 'AHTN|Puppet' -Cycles 100
#>
param(
    [string]$Binary = "",
    [string]$Map = "maps/16x16/basesWorkers16x16.xml",
    [int]$Cycles = 4000,
    [int]$Seed = 12345,
    [int]$Repeats = 1,
    [int]$Warmup = 1,
    [int]$TimeoutSec = 3600,
    [string]$Filter = "",
    [string]$OutFile = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if ($Binary -eq "") {
    $Binary = Join-Path $Root "rust\target\release\examples\ai_dump.exe"
}
$BinaryPath = (Resolve-Path $Binary).Path
if (-not (Test-Path $BinaryPath)) { throw "missing binary: $BinaryPath" }
if ($OutFile -eq "") {
    $OutFile = Join-Path $Root "docs\ai\performance\data\ai_fixed_bench_16x16.csv"
}
$OutFilePath = [IO.Path]::GetFullPath($OutFile)

$mapPath = if (Test-Path $Map) {
    (Resolve-Path $Map).Path
} elseif (Test-Path (Join-Path $Root $Map)) {
    (Resolve-Path (Join-Path $Root $Map)).Path
} else {
    throw "map not found: $Map"
}

# Faithful -> fixed pairs. `Profile` selects the fixed-work environment.
$pairs = @(
    @{ F = "ai.abstraction.WorkerRush"; X = "WorkerRushFixed"; P = "plain" },
    @{ F = "ai.abstraction.LightRush"; X = "LightRushFixed"; P = "plain" },
    @{ F = "ai.abstraction.HeavyRush"; X = "HeavyRushFixed"; P = "plain" },
    @{ F = "ai.abstraction.RangedRush"; X = "RangedRushFixed"; P = "plain" },
    @{ F = "ai.abstraction.WorkerDefense"; X = "WorkerDefenseFixed"; P = "plain" },
    @{ F = "ai.abstraction.LightDefense"; X = "LightDefenseFixed"; P = "plain" },
    @{ F = "ai.abstraction.HeavyDefense"; X = "HeavyDefenseFixed"; P = "plain" },
    @{ F = "ai.abstraction.RangedDefense"; X = "RangedDefenseFixed"; P = "plain" },
    @{ F = "ai.abstraction.WorkerRushPlusPlus"; X = "WorkerRushPlusPlusFixed"; P = "plain" },
    @{ F = "ai.abstraction.cRush.CRush_V1"; X = "CRush_V1Fixed"; P = "plain" },
    @{ F = "ai.abstraction.cRush.CRush_V2"; X = "CRush_V2Fixed"; P = "plain" },
    @{ F = "ai.abstraction.partialobservability.POWorkerRush"; X = "POWorkerRushFixed"; P = "plain" },
    @{ F = "ai.abstraction.partialobservability.POLightRush"; X = "POLightRushFixed"; P = "plain" },
    @{ F = "ai.abstraction.partialobservability.POHeavyRush"; X = "POHeavyRushFixed"; P = "plain" },
    @{ F = "ai.abstraction.partialobservability.PORangedRush"; X = "PORangedRushFixed"; P = "plain" },
    @{ F = "ai.ahtn.AHTNAI"; X = "AHTNAIFixed"; P = "ahtn" },
    @{ F = "ai.mcts.uct.UCT"; X = "UCTFixed"; P = "mcts" },
    @{ F = "ai.mcts.uct.UCTUnitActions"; X = "UCTUnitActionsFixed"; P = "mcts" },
    @{ F = "ai.mcts.believestatemcts.BS1_NaiveMCTS"; X = "BS1_NaiveMCTSFixed"; P = "mcts" },
    @{ F = "ai.mcts.believestatemcts.BS2_NaiveMCTS"; X = "BS2_NaiveMCTSFixed"; P = "mcts" },
    @{ F = "ai.mcts.believestatemcts.BS3_NaiveMCTS"; X = "BS3_NaiveMCTSFixed"; P = "mcts" },
    @{ F = "ai.mcts.mlps.MLPSMCTS"; X = "MLPSMCTSFixed"; P = "mcts" },
    @{ F = "ai.puppet.PuppetNoPlan"; X = "PuppetNoPlanFixed"; P = "puppet" },
    @{ F = "ai.puppet.PuppetSearchAB"; X = "PuppetSearchABFixed"; P = "puppet" },
    @{ F = "ai.puppet.PuppetSearchMCTS"; X = "PuppetSearchMCTSFixed"; P = "puppet" },
    @{ F = "ai.minimax.ABCD.ABCD"; X = "ABCDFixed"; P = "abcd" },
    @{ F = "ai.minimax.ABCD.IDABCD"; X = "IDABCDFixed"; P = "minimax" },
    @{ F = "ai.minimax.RTMiniMax.IDRTMinimaxRandomized"; X = "IDRTMinimaxRandomizedFixed"; P = "time20" },
    @{ F = "ai.coac.CoacAI"; X = "CoacAIFixed"; P = "plain" },
    @{ F = "mayariBot.mayari"; X = "MayariFixed"; P = "plain" },
    @{ F = "GNS.Droplet"; X = "DropletFixed"; P = "bots" },
    @{ F = "ai.competition.GRojoA3N.GuidedRojoA3N"; X = "GuidedRojoA3NFixed"; P = "bots" },
    @{ F = "ai.competition.IzanagiBot.Izanagi"; X = "IzanagiFixed"; P = "bots" },
    @{ F = "ai.JZ.MixedBot"; X = "MixedBotFixed"; P = "budget-bots" },
    @{ F = "ai.competition.tiamat.Tiamat"; X = "TiamatFixed"; P = "budget-bots" }
)

if ($Filter -ne "") {
    $pairs = $pairs | Where-Object { $_.F -match $Filter -or $_.X -match $Filter }
    if ($pairs.Count -eq 0) { throw "filter matched no pairs: $Filter" }
}

$envNames = @(
    "AI_TIME_BUDGET_MS", "AI_ITERATIONS_BUDGET", "AI_AHTN_ITERATIONS",
    "AI_AHTN_PLAYOUT_LOOKAHEAD", "AI_PUPPET_ITERATIONS", "AI_PUPPET_PLAN_PLAYOUTS",
    "AI_BOT_ITERATIONS", "AI_MINIMAX_LOOKAHEAD", "AI_MINIMAX_ITERATIONS",
    "AI_MINIMAX_ABCD_DEPTH", "AI_MINIMAX_ABCD_PLAYOUT", "AI_IDRTMINIMAX_HORIZON",
    "AI_PGS_ITERATIONS", "AI_PGS_LOOKAHEAD", "AI_PGS_I", "AI_PGS_R",
    "AI_ISOLATE_UNIT_IDS", "AI_TIMING", "AI_STATS"
)
$previous = @{}
foreach ($name in $envNames) { $previous[$name] = [Environment]::GetEnvironmentVariable($name) }

function Set-Profile([string]$profile) {
    foreach ($name in $envNames) { Remove-Item "Env:\$name" -ErrorAction SilentlyContinue }
    switch ($profile) {
        "ahtn" {
            $env:AI_AHTN_ITERATIONS = "20"
            $env:AI_AHTN_PLAYOUT_LOOKAHEAD = "0"
        }
        "mcts" { $env:AI_ITERATIONS_BUDGET = "100" }
        "puppet" {
            $env:AI_PUPPET_ITERATIONS = "100"
            $env:AI_PUPPET_PLAN_PLAYOUTS = "100"
        }
        "abcd" {
            $env:AI_MINIMAX_ABCD_DEPTH = "2"
            $env:AI_MINIMAX_ABCD_PLAYOUT = "10"
        }
        "minimax" { $env:AI_MINIMAX_ITERATIONS = "20" }
        "time20" { $env:AI_TIME_BUDGET_MS = "20" }
        "bots" { $env:AI_BOT_ITERATIONS = "100" }
        # MixedBot caps its override at 5 ms; Tiamat caps its inner SSS at 2 ms.
        "budget-bots" { $env:AI_BOT_ITERATIONS = "2" }
        "plain" { }
        default { throw "unknown profile: $profile" }
    }
    $env:AI_ISOLATE_UNIT_IDS = "1"
    $env:AI_TIMING = "1"
}

function Invoke-Dump([string]$aiName) {
    $runArgs = @(
        $mapPath, "1", "1", "$Seed", "$Cycles", "1", "1000000", $aiName, $aiName
    )
    $stdout = [IO.Path]::GetTempFileName()
    $stderr = [IO.Path]::GetTempFileName()
    try {
        $quoted = ($runArgs | ForEach-Object { '"' + ($_ -replace '"', '\"') + '"' }) -join ' '
        $process = Start-Process -FilePath $BinaryPath -ArgumentList $quoted `
            -PassThru -NoNewWindow `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        if (-not $process.WaitForExit($TimeoutSec * 1000)) {
            $process.Kill()
            throw "timeout after ${TimeoutSec}s: $aiName"
        }
        $process.Refresh()
        $lines = Get-Content $stdout
        $err = Get-Content $stderr -ErrorAction SilentlyContinue
        $totalMs = 0.0
        $decisions = 0
        $finalTime = $Cycles
        $winner = -1
        $actions = 0
        foreach ($line in $lines) {
            if ($line -match '^TIME\s+\d+\s+[01]\s+([0-9.]+)') {
                $totalMs += [double]$Matches[1]
                $decisions++
            } elseif ($line -match '^FINAL\s+(-?\d+)\s+(-?\d+)\s+(\d+)') {
                $finalTime = [int]$Matches[1]
                $winner = [int]$Matches[2]
                $actions = [int]$Matches[3]
            }
        }
        if ($decisions -eq 0) {
            throw "no TIME lines: $aiName`n$($err -join "`n")"
        }
        [pscustomobject]@{
            TotalMs = $totalMs
            Decisions = $decisions
            MsPerDecision = $totalMs / $decisions
            Cycles = $finalTime
            Winner = $winner
            Actions = $actions
        }
    } finally {
        Remove-Item $stdout, $stderr -Force -ErrorAction SilentlyContinue
    }
}

function Get-Median([double[]]$values) {
    if ($values.Count -eq 0) { return 0.0 }
    $sorted = @($values | Sort-Object)
    $middle = [int][Math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2 -eq 1) { return [double]$sorted[$middle] }
    return ([double]$sorted[$middle - 1] + [double]$sorted[$middle]) / 2.0
}

$rows = @()
$summaries = @()
$index = 0
$total = $pairs.Count * 2
try {
    foreach ($pair in $pairs) {
        Set-Profile $pair.P
        $results = @{}
        foreach ($variant in @("Faithful", "Fixed")) {
            $name = if ($variant -eq "Faithful") { $pair.F } else { $pair.X }
            $index++
            for ($w = 0; $w -lt $Warmup; $w++) {
                Invoke-Dump $name | Out-Null
            }
            $runs = @()
            for ($r = 0; $r -lt $Repeats; $r++) {
                $run = Invoke-Dump $name
                $runs += $run
                $rows += [pscustomobject]@{
                    Pair = "$($pair.F) -> $($pair.X)"
                    Profile = $pair.P
                    Variant = $variant
                    AI = $name
                    TotalMs = [Math]::Round($run.TotalMs, 3)
                    Decisions = $run.Decisions
                    MsPerDecision = [Math]::Round($run.MsPerDecision, 5)
                    Cycles = $run.Cycles
                    Winner = $run.Winner
                    Actions = $run.Actions
                }
                Write-Host ("[{0}/{1}] {2} {3}: {4:N3} ms total, {5} decisions, {6:N5} ms/decision, cycles={7}" -f `
                    $index, $total, $variant, $pair.X, $run.TotalMs, $run.Decisions, `
                    $run.MsPerDecision, $run.Cycles)
            }
            $results[$variant] = [pscustomobject]@{
                MsPerDecision = Get-Median @($runs | ForEach-Object { $_.MsPerDecision })
                TotalMs = Get-Median @($runs | ForEach-Object { $_.TotalMs })
                Decisions = Get-Median @($runs | ForEach-Object { [double]$_.Decisions })
                Cycles = Get-Median @($runs | ForEach-Object { [double]$_.Cycles })
            }
        }
        $faithful = $results["Faithful"]
        $fixed = $results["Fixed"]
        $ratio = if ($faithful.MsPerDecision -gt 0) {
            $fixed.MsPerDecision / $faithful.MsPerDecision
        } else {
            1.0
        }
        $deltaPct = ($ratio - 1.0) * 100.0
        $summaries += [pscustomobject]@{
            Pair = "$($pair.F) -> $($pair.X)"
            Profile = $pair.P
            FaithfulMsPerDecision = [Math]::Round($faithful.MsPerDecision, 5)
            FixedMsPerDecision = [Math]::Round($fixed.MsPerDecision, 5)
            Ratio = [Math]::Round($ratio, 3)
            FixedVsFaithfulPct = [Math]::Round($deltaPct, 1)
            FaithfulDecisions = [int]$faithful.Decisions
            FixedDecisions = [int]$fixed.Decisions
            FaithfulCycles = [int]$faithful.Cycles
            FixedCycles = [int]$fixed.Cycles
        }
        Write-Host ("== {0}: faithful {1:N5} ms/dec, fixed {2:N5} ms/dec, fixed/faithful {3:N3}x ({4:+0.0;-0.0}%)" -f `
            $pair.X, $faithful.MsPerDecision, $fixed.MsPerDecision, $ratio, $deltaPct)
    }
} finally {
    foreach ($name in $envNames) {
        $value = $previous[$name]
        if ($null -eq $value) {
            Remove-Item "Env:\$name" -ErrorAction SilentlyContinue
        } else {
            Set-Item "Env:\$name" $value
        }
    }
}

$rows | Export-Csv -Path $OutFilePath -NoTypeInformation -Encoding UTF8
$summaryPath = [IO.Path]::ChangeExtension($OutFilePath, ".summary.csv")
$summaries | Export-Csv -Path $summaryPath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "Summary (fixed vs faithful, per decision)"
$summaries | Sort-Object -Property FixedVsFaithfulPct -Descending | Format-Table -AutoSize
Write-Host "Raw rows: $OutFilePath"
Write-Host "Summary:  $summaryPath"
