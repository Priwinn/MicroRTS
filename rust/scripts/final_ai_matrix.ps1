<#
.SYNOPSIS
  Runs the final post-optimization Java-vs-Rust AI benchmark matrix.

.DESCRIPTION
  Serialized wrapper around ai_benchmark.ps1. Builds must already be current;
  pass -SkipBuild to reuse the merged branch binaries. Each case writes its own
  CSV so a long run can be inspected incrementally.
#>
param(
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Bench = Join-Path $PSScriptRoot "ai_benchmark.ps1"
$OutDir = Join-Path $Root "docs"

function Invoke-Bench([string[]]$Arguments) {
    & $Bench @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "ai_benchmark.ps1 failed: $($Arguments -join ' ')"
    }
}

$common = @()
if ($SkipBuild) { $common += "-SkipBuild" }

$mcts = @(
    "ai.mcts.uct.UCT",
    "ai.mcts.naivemcts.NaiveMCTS",
    "ai.mcts.naivemcts.TwoPhaseNaiveMCTS",
    "ai.mcts.naivemcts.TwoPhaseNaiveMCTSPerNode",
    "ai.mcts.informedmcts.InformedNaiveMCTS",
    "ai.mcts.believestatemcts.BS1_NaiveMCTS",
    "ai.mcts.believestatemcts.BS2_NaiveMCTS",
    "ai.mcts.believestatemcts.BS3_NaiveMCTS",
    "ai.mcts.mlps.MLPSMCTS"
)
$bots = @(
    "GNS.Droplet",
    "ai.competition.GRojoA3N.GuidedRojoA3N",
    "ai.competition.IzanagiBot.Izanagi",
    "ai.JZ.MixedBot",
    "ai.competition.tiamat.Tiamat"
)
$unboundedMinimax = @(
    "ai.minimax.RTMiniMax.RTMinimax",
    "ai.minimax.RTMiniMax.IDRTMinimax",
    "ai.minimax.ABCD.ABCD"
)

Write-Host "=== fixed 8x8 ==="
Invoke-Bench (@("-Mode", "fixed", "-Maps", @("maps/8x8/basesWorkers8x8.xml"),
    "-Cycles", "40", "-Warmup", "1",
    "-OutFile", (Join-Path $OutDir "ai_benchmark_fixed_8x8_optimized.csv")) + $common)

Write-Host "=== fixed melee (tractable subset) ==="
Invoke-Bench (@("-Mode", "fixed", "-Maps", @("maps/melee14x12Mixed18.xml"),
    "-Cycles", "40", "-Warmup", "1", "-ExcludeAi", $unboundedMinimax,
    "-OutFile", (Join-Path $OutDir "ai_benchmark_fixed_melee_optimized.csv")) + $common)

Write-Host "=== 50 ms full game ==="
Invoke-Bench (@("-Mode", "time50", "-Maps", @(
        "maps/8x8/basesWorkers8x8.xml",
        "maps/melee14x12Mixed18.xml"),
    "-Cycles", "20", "-Warmup", "1",
    "-OutFile", (Join-Path $OutDir "ai_benchmark_time50_optimized.csv")) + $common)

Write-Host "=== 50 ms first-cycle MCTS ==="
Invoke-Bench (@("-Mode", "time50", "-Maps", @(
        "maps/8x8/basesWorkers8x8.xml",
        "maps/melee14x12Mixed18.xml"),
    "-Ai", $mcts, "-Cycles", "1", "-Warmup", "1",
    "-OutFile", (Join-Path $OutDir "ai_benchmark_time50_first_optimized.csv")) + $common)

Write-Host "=== 50 ms randomized bots ==="
Invoke-Bench (@("-Mode", "time50", "-Maps", @("maps/8x8/basesWorkers8x8.xml"),
    "-Ai", $bots, "-Cycles", "10", "-Warmup", "1",
    "-OutFile", (Join-Path $OutDir "ai_benchmark_time50_bots_optimized.csv")) + $common)

Write-Host "final matrix complete"
