<#
.SYNOPSIS
  Faithful vs fixed head-to-head win-rate benchmark.

.DESCRIPTION
  Plays the faithful controller against its `*Fixed` counterpart on the same
  16x16 map with identical fixed-work budgets. For every seed both side
  assignments are played (faithful as player 0 and as player 1), so a map-side
  bias cannot decide the match.

.EXAMPLE
  ./scripts/ai_fixed_winrate.ps1 -Cycles 4000

.EXAMPLE
  ./scripts/ai_fixed_winrate.ps1 -Filter 'Puppet|AHTN' -Seeds 12345,12346
#>
param(
    [string]$Binary = "",
    [string]$Map = "maps/16x16/basesWorkers16x16.xml",
    [int]$Cycles = 4000,
    [int]$SeedStart = 12345,
    [int]$NumSeeds = 5,
    # >0 uses the Java tournament convention: set AIWithComputationBudget
    # TIME_BUDGET to this many milliseconds and clear all fixed-work settings.
    [int]$TimeBudgetMs = 100,
    [int]$TimeoutSec = 1800,
    [string]$Filter = "",
    [string]$ExcludeFilter = "",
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
    $OutFile = Join-Path $Root "docs\ai\performance\data\ai_fixed_winrate_16x16.csv"
}
$OutFilePath = [IO.Path]::GetFullPath($OutFile)

$mapPath = if (Test-Path $Map) {
    (Resolve-Path $Map).Path
} elseif (Test-Path (Join-Path $Root $Map)) {
    (Resolve-Path (Join-Path $Root $Map)).Path
} else {
    throw "map not found: $Map"
}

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
if ($ExcludeFilter -ne "") {
    $pairs = $pairs | Where-Object { $_.F -notmatch $ExcludeFilter -and $_.X -notmatch $ExcludeFilter }
    if ($pairs.Count -eq 0) { throw "exclude filter removed all pairs: $ExcludeFilter" }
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
    if ($script:TimeBudgetMs -gt 0) {
        # Java tournament convention: AIWithComputationBudget.TIME_BUDGET is
        # the per-getAction cap; iteration budgets are disabled.
        $env:AI_TIME_BUDGET_MS = "$($script:TimeBudgetMs)"
        $env:AI_ISOLATE_UNIT_IDS = "1"
        $env:AI_TIMING = "1"
        return
    }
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
        "budget-bots" { $env:AI_BOT_ITERATIONS = "2" }
        "plain" { }
        default { throw "unknown profile: $profile" }
    }
    $env:AI_ISOLATE_UNIT_IDS = "1"
    $env:AI_TIMING = "1"
}

function Invoke-Match([string]$ai1, [string]$ai2, [int]$seed) {
    $runArgs = @(
        $mapPath, "1", "1", "$seed", "$Cycles", "1", "1000000", $ai1, $ai2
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
            throw "timeout after ${TimeoutSec}s: $ai1 vs $ai2 seed=$seed"
        }
        $lines = Get-Content $stdout
        $err = Get-Content $stderr -ErrorAction SilentlyContinue
        $winner = -2
        $finalTime = $Cycles
        $actions = 0
        $totalMs = 0.0
        $decisions = 0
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
        if ($winner -eq -2) {
            throw "no FINAL line: $ai1 vs $ai2 seed=$seed`n$($err -join "`n")"
        }
        [pscustomobject]@{
            Winner = $winner
            Cycles = $finalTime
            Actions = $actions
            TotalMs = $totalMs
            Decisions = $decisions
        }
    } finally {
        Remove-Item $stdout, $stderr -Force -ErrorAction SilentlyContinue
    }
}

$rows = @()
$summaries = @()
$gameIndex = 0
$seeds = @($SeedStart..($SeedStart + $NumSeeds - 1))
$totalGames = $pairs.Count * $seeds.Count * 2
try {
    foreach ($pair in $pairs) {
        Set-Profile $pair.P
        $effectiveProfile = if ($TimeBudgetMs -gt 0) { "time$($TimeBudgetMs)ms" } else { $pair.P }
        $faithfulWins = 0
        $fixedWins = 0
        $draws = 0
        $cycleSum = 0
        $games = 0
        foreach ($seed in $seeds) {
            foreach ($faithfulPlayer in @(0, 1)) {
                $gameIndex++
                $ai1 = if ($faithfulPlayer -eq 0) { $pair.F } else { $pair.X }
                $ai2 = if ($faithfulPlayer -eq 0) { $pair.X } else { $pair.F }
                $result = Invoke-Match $ai1 $ai2 $seed
                $outcome = "Draw"
                if ($result.Winner -eq $faithfulPlayer) {
                    $outcome = "Faithful"
                    $faithfulWins++
                } elseif ($result.Winner -eq (1 - $faithfulPlayer)) {
                    $outcome = "Fixed"
                    $fixedWins++
                } else {
                    $draws++
                }
                $games++
                $cycleSum += $result.Cycles
                $rows += [pscustomobject]@{
                    Pair = "$($pair.F) vs $($pair.X)"
                    Profile = $effectiveProfile
                    Seed = $seed
                    FaithfulPlayer = $faithfulPlayer
                    Winner = $result.Winner
                    Outcome = $outcome
                    Cycles = $result.Cycles
                    Actions = $result.Actions
                    TotalMs = [Math]::Round($result.TotalMs, 3)
                    Decisions = $result.Decisions
                }
                Write-Host ("[{0}/{1}] {2} vs {3} seed={4} faithful=P{5}: {6} (cycle {7})" -f `
                    $gameIndex, $totalGames, $pair.F, $pair.X, $seed, $faithfulPlayer, `
                    $outcome, $result.Cycles)
            }
        }
        $decisive = $faithfulWins + $fixedWins
        $fixedRate = if ($games -gt 0) { $fixedWins / $games } else { 0.0 }
        $fixedDecisive = if ($decisive -gt 0) { $fixedWins / $decisive } else { 0.0 }
        $faithfulRate = if ($games -gt 0) { $faithfulWins / $games } else { 0.0 }
        $summaries += [pscustomobject]@{
            Pair = "$($pair.F) vs $($pair.X)"
            Profile = $effectiveProfile
            Games = $games
            FaithfulWins = $faithfulWins
            FixedWins = $fixedWins
            Draws = $draws
            FaithfulWinRate = [Math]::Round($faithfulRate, 3)
            FixedWinRate = [Math]::Round($fixedRate, 3)
            FixedDecisiveRate = [Math]::Round($fixedDecisive, 3)
            AvgCycles = [Math]::Round($cycleSum / [Math]::Max($games, 1), 1)
        }
        Write-Host ("== {0}: faithful {1} - fixed {2} - draws {3} (fixed win rate {4:P1}, decisive {5:P1})" -f `
            $pair.X, $faithfulWins, $fixedWins, $draws, $fixedRate, $fixedDecisive)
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
Write-Host "Summary (faithful vs fixed)"
$summaries | Sort-Object -Property FixedWinRate -Descending | Format-Table -AutoSize
Write-Host "Raw games: $OutFilePath"
Write-Host "Summary:   $summaryPath"
