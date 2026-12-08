<#
.SYNOPSIS
  Java/Rust AI equivalence harness with fast/standard/full profiles.

.DESCRIPTION
  Compares the exact ordered PlayerAction stream and sampled states between the
  Java AI and the ported Rust AI for the same map, UTT, conflict policy, seed
  and opponent. The Java driver is rust/tools/java/AiDump.java; the Rust driver
  is examples/ai_dump.rs.

  Fast mode: representative deterministic AI per family, one small map, short
  run. Standard mode: all deterministic ported AIs, two maps, two seeds. Full
  mode: adds the seedable randomized families and the largest default map set.

  Java's RandomAI and PlayerActionGenerator.getRandom() allocate a new Random
  internally, so they are not exactly comparable without modifying the Java
  reference. Full mode reports them as smoke-only instead of failing them.
#>
param(
    [ValidateSet("fast", "standard", "full")]
    [string]$Mode = "fast",
    [string[]]$Maps = @(),
    [long[]]$Seeds = @(),
    [int]$Cycles = 0,
    [int]$ActionInterval = 0,
    [int]$StateInterval = 0,
    [string[]]$Ai = @(),
    [string[]]$Opponents = @(),
    # AHTN defaults to a wall-clock budget, which cannot be reproduced exactly
    # across JVMs/native code. Both drivers switch to this fixed playout budget
    # when it is positive. Use 0 to test the stock wall-clock behavior instead.
    [int]$AhtnIterations = 100,
    # Puppet also defaults to wall-clock budgets; fixed leaf counts make its
    # search deterministic. Use 0 to test the stock time-budget behavior.
    [int]$PuppetIterations = 1000,
    [int]$PuppetPlanPlayouts = 1000,
    # RTMinimax's Java default horizon is 50 game cycles, which is impractical
    # on melee maps. IDABCD needs a fixed iteration budget to be deterministic.
    [int]$MinimaxLookahead = 4,
    [int]$MinimaxIterations = 50,
    [int]$MinimaxAbcdDepth = 2,
    [int]$MinimaxAbcdPlayout = 20,
    # IDRTMinimax's Java runtime is wall-clock driven, so its stock action
    # stream is not exactly comparable. Setting this > 0 makes both drivers
    # call its deterministic fixed-horizon search directly (a complete search
    # to that many game cycles ahead, with no wall-clock cutoff); 0 keeps the
    # stock wall-clock behavior used by the default profiles.
    [int]$IdrtMinimaxHorizon = 0,
    # PGSAI defaults to a 100 ms search; fixed playouts make it deterministic.
    [int]$PgsIterations = 20,
    [int]$PgsLookahead = 5,
    [int]$PgsI = 1,
    [int]$PgsR = 0,
    # Keep minimax cases on the small map and cap their length; its branching
    # factor makes the melee map and full 250-cycle runs disproportionately slow.
    [string[]]$MinimaxMaps = @(),
    [int]$MinimaxCycles = 60,
    [switch]$KeepPlanningUnitIds,
    # Treat known-simplified controllers as failures instead of reporting them
    # separately. Use this when checking whether a wrapper has been finished.
    [switch]$Strict,
    [switch]$IncludeRandom,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Sep = [IO.Path]::PathSeparator
$Classes = Join-Path $Root "rust\target\java-classes"
$JavaCp = "$Classes$Sep$(Join-Path $Root 'lib\*')$Sep$(Join-Path $Root 'lib\bots\*')"
$RustDump = Join-Path $Root "rust\target\release\examples\ai_dump.exe"
$CargoDir = Join-Path $Root "rust"

function Resolve-Map([string]$Name) {
    if (Test-Path $Name) { return (Resolve-Path $Name).Path }
    $candidate = Join-Path $Root $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    $candidate = Join-Path (Join-Path $Root "maps") $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    throw "map not found: $Name"
}

$deterministic = @(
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
    "ai.portfolio.portfoliogreedysearch.PGSAI",
    "ai.minimax.RTMiniMax.RTMinimax",
    "ai.minimax.RTMiniMax.IDRTMinimax",
    "ai.minimax.ABCD.ABCD",
    "ai.minimax.ABCD.IDABCD",
    "ai.ahtn.AHTNAI",
    "ai.puppet.PuppetNoPlan",
    "ai.puppet.PuppetSearchAB"
)

$fast = @(
    "ai.abstraction.WorkerRush",
    "ai.ahtn.AHTNAI",
    "ai.puppet.PuppetNoPlan"
)

# These controllers are still Java-faithful wrappers over the simplified
# Rust minimax core. Report mismatches separately instead of failing the whole
# profile; `-Strict` turns them back into failures.
$knownGaps = @(
    # IDRTMinimax is wall-clock driven in Java and ignores its iteration budget;
    # it needs a Java-side fixed-horizon mode for exact stream comparison.
    "ai.minimax.RTMiniMax.IDRTMinimax"
)

$minimax = @(
    "ai.minimax.RTMiniMax.RTMinimax",
    "ai.minimax.RTMiniMax.IDRTMinimax",
    "ai.minimax.RTMiniMax.IDRTMinimaxRandomized",
    "ai.minimax.ABCD.ABCD",
    "ai.minimax.ABCD.IDABCD"
)

# These use unseeded Random instances or a local new Random() inside Java.
# They are useful for smoke testing, not exact action-stream comparison.
$random = @(
    "ai.RandomAI",
    "ai.RandomBiasedAI",
    "ai.RandomBiasedSingleUnitAI",
    "ai.abstraction.EconomyRush",
    "ai.abstraction.SimpleEconomyRush",
    "ai.abstraction.EconomyMilitaryRush",
    "ai.abstraction.EconomyRushBurster",
    "ai.abstraction.EMRDeterministico",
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
    "ai.mcts.believestatemcts.BS3_NaiveMCTS",
    "ai.mcts.mlps.MLPSMCTS",
    "ai.minimax.RTMiniMax.IDRTMinimaxRandomized",
    "ai.montecarlo.lsi.LSI",
    "ai.portfolio.PortfolioAI",
    "ai.montecarlo.MonteCarlo",
    "ai.stochastic.UnitActionProbabilityDistributionAI",
    "ai.puppet.PuppetSearchMCTS",
    # External bots from lib/bots. Their Java references use time-seeded RNGs
    # and/or millisecond search budgets, so these are smoke checks.
    "ai.coac.CoacAI",
    "mayariBot.mayari",
    "ai.competition.tiamat.Tiamat",
    "GNS.Droplet",
    "ai.competition.GRojoA3N.GuidedRojoA3N",
    "ai.competition.rojobot.Rojo",
    "ai.CMAB.GuidedA3NW",
    "ai.competition.IzanagiBot.Izanagi",
    "ai.JZ.MixedBot"
)

if ($Ai.Count -eq 0) {
    $Ai = switch ($Mode) {
        "fast" { $fast }
        "standard" { $deterministic }
        "full" { if ($IncludeRandom) { $deterministic + $random } else { $deterministic } }
    }
}

if ($Opponents.Count -eq 0) {
    $Opponents = switch ($Mode) {
        "fast" { @("ai.PassiveAI", "ai.abstraction.WorkerRush") }
        "standard" { @("ai.PassiveAI", "ai.abstraction.WorkerRush", "ai.abstraction.LightRush") }
        "full" { @("ai.PassiveAI", "ai.abstraction.WorkerRush", "ai.abstraction.LightRush", "ai.abstraction.RangedRush") }
    }
}

if ($Maps.Count -eq 0) {
    $Maps = switch ($Mode) {
        "fast" { @("maps\8x8\basesWorkers8x8.xml") }
        "standard" { @("maps\8x8\basesWorkers8x8.xml", "maps\melee14x12Mixed18.xml") }
        "full" { @("maps\8x8\basesWorkers8x8.xml", "maps\melee14x12Mixed18.xml", "maps\barricades24x24.xml") }
    }
}
$mapFiles = $Maps | ForEach-Object { Resolve-Map $_ }

if ($MinimaxMaps.Count -eq 0) {
    $MinimaxMaps = @("maps\8x8\basesWorkers8x8.xml")
}
$minimaxMapFiles = $MinimaxMaps | ForEach-Object { Resolve-Map $_ }

if ($Seeds.Count -eq 0) {
    $Seeds = switch ($Mode) {
        "fast" { @(12345) }
        "standard" { @(1, 12345) }
        "full" { @(1, 7, 12345) }
    }
}
if ($Cycles -eq 0) {
    $Cycles = switch ($Mode) { "fast" { 80 } "standard" { 250 } "full" { 500 } }
}
if ($ActionInterval -eq 0) {
    $ActionInterval = switch ($Mode) { "fast" { 5 } "standard" { 5 } "full" { 1 } }
}
if ($StateInterval -eq 0) {
    $StateInterval = switch ($Mode) { "fast" { 20 } "standard" { 50 } "full" { 50 } }
}

if (-not $SkipBuild) {
    New-Item -ItemType Directory -Force $Classes | Out-Null
    Write-Host "== compiling Java core + AI tree + AiDump =="
    $core = @(
        "src\util\Pair.java",
        "src\util\XMLWriter.java",
        "src\util\Sampler.java",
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
    $aiFiles = Get-ChildItem (Join-Path $Root "src\ai") -Recurse -Filter *.java |
        Where-Object { $_.FullName -notmatch "\\ahtn\\visualization\\" } |
        ForEach-Object { $_.FullName }
    # A worktree path can push the full javac argument list past the Windows
    # command-line limit. Put the same arguments in an @argfile.
    $argFile = Join-Path $Classes "ai-equivalence-javac.args"
    # javac's argfile parser does not reliably expand `lib/*`; enumerate jars.
    $libJars = Get-ChildItem (Join-Path $Root "lib") -Filter *.jar |
        ForEach-Object { $_.FullName }
    $compileCp = (@($Classes) + $libJars) -join $Sep
    $argLines = @(
        "-encoding", "UTF-8",
        "-cp", "`"$($compileCp.Replace('\', '/'))`"",
        "-sourcepath", "`"$((Join-Path $Root 'src').Replace('\', '/'))`"",
        "-d", "`"$($Classes.Replace('\', '/'))`""
    )
    $argLines += ($core + $units + $aiFiles + (Join-Path $Root "rust\tools\java\AiDump.java")) |
        ForEach-Object { "`"$($_.Replace('\', '/'))`"" }
    Set-Content -Path $argFile -Value $argLines -Encoding ASCII
    $javacLog = Join-Path $Classes "ai-equivalence-javac.log"
    $previousEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & javac "@$argFile" 2> $javacLog
    $javacExit = $LASTEXITCODE
    $ErrorActionPreference = $previousEap
    if ($javacExit -ne 0) {
        Get-Content $javacLog -ErrorAction SilentlyContinue
        throw "javac failed"
    }

    Push-Location $CargoDir
    try {
        $previousEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        cargo build --release --example ai_dump 2>&1 | Write-Host
        $cargoExit = $LASTEXITCODE
        $ErrorActionPreference = $previousEap
        if ($cargoExit -ne 0) { throw "cargo build failed" }
    } finally {
        Pop-Location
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
        $e = if ($i -lt $Expected.Count) { $Expected[$i] } else { "<missing>" }
        $a = if ($i -lt $Actual.Count) { $Actual[$i] } else { "<missing>" }
        if ($e -cne $a) { return $i }
    }
    return -1
}

$total = 0
$failed = 0
$known = 0
$smoke = 0
$failedCases = @()
$knownCases = @()
$ErrorActionPreference = "Continue"

$previousAhtnIterations = $env:AI_AHTN_ITERATIONS
$previousPuppetIterations = $env:AI_PUPPET_ITERATIONS
$previousPuppetPlanPlayouts = $env:AI_PUPPET_PLAN_PLAYOUTS
$previousMinimaxLookahead = $env:AI_MINIMAX_LOOKAHEAD
$previousMinimaxIterations = $env:AI_MINIMAX_ITERATIONS
$previousMinimaxAbcdDepth = $env:AI_MINIMAX_ABCD_DEPTH
$previousMinimaxAbcdPlayout = $env:AI_MINIMAX_ABCD_PLAYOUT
$previousIdrtMinimaxHorizon = $env:AI_IDRTMINIMAX_HORIZON
$previousPgsIterations = $env:AI_PGS_ITERATIONS
$previousPgsLookahead = $env:AI_PGS_LOOKAHEAD
$previousPgsI = $env:AI_PGS_I
$previousPgsR = $env:AI_PGS_R
$previousIsolateUnitIds = $env:AI_ISOLATE_UNIT_IDS
if ($AhtnIterations -gt 0) {
    $env:AI_AHTN_ITERATIONS = "$AhtnIterations"
} elseif (Test-Path Env:\AI_AHTN_ITERATIONS) {
    Remove-Item Env:\AI_AHTN_ITERATIONS
}
if ($PuppetIterations -gt 0) {
    $env:AI_PUPPET_ITERATIONS = "$PuppetIterations"
    $env:AI_PUPPET_PLAN_PLAYOUTS = "$PuppetPlanPlayouts"
} else {
    Remove-Item Env:\AI_PUPPET_ITERATIONS -ErrorAction SilentlyContinue
    Remove-Item Env:\AI_PUPPET_PLAN_PLAYOUTS -ErrorAction SilentlyContinue
}
if ($MinimaxLookahead -gt 0) {
    $env:AI_MINIMAX_LOOKAHEAD = "$MinimaxLookahead"
} else {
    Remove-Item Env:\AI_MINIMAX_LOOKAHEAD -ErrorAction SilentlyContinue
}
if ($MinimaxIterations -gt 0) {
    $env:AI_MINIMAX_ITERATIONS = "$MinimaxIterations"
} else {
    Remove-Item Env:\AI_MINIMAX_ITERATIONS -ErrorAction SilentlyContinue
}
$env:AI_MINIMAX_ABCD_DEPTH = "$MinimaxAbcdDepth"
$env:AI_MINIMAX_ABCD_PLAYOUT = "$MinimaxAbcdPlayout"
if ($IdrtMinimaxHorizon -gt 0) {
    $env:AI_IDRTMINIMAX_HORIZON = "$IdrtMinimaxHorizon"
} else {
    Remove-Item Env:\AI_IDRTMINIMAX_HORIZON -ErrorAction SilentlyContinue
}
$env:AI_PGS_ITERATIONS = "$PgsIterations"
$env:AI_PGS_LOOKAHEAD = "$PgsLookahead"
$env:AI_PGS_I = "$PgsI"
$env:AI_PGS_R = "$PgsR"
if ($KeepPlanningUnitIds) {
    Remove-Item Env:\AI_ISOLATE_UNIT_IDS -ErrorAction SilentlyContinue
} else {
    $env:AI_ISOLATE_UNIT_IDS = "1"
}

$total = 0
foreach ($map in $mapFiles) {
    foreach ($seed in $Seeds) {
        foreach ($aiName in $Ai) {
            if (($minimax -contains $aiName) -and ($minimaxMapFiles -notcontains $map)) {
                continue
            }
            foreach ($opponent in $Opponents) {
                $total++
            }
        }
    }
}
$caseIndex = 0
$scriptStart = Get-Date

try {
foreach ($map in $mapFiles) {
    foreach ($seed in $Seeds) {
        foreach ($aiName in $Ai) {
            foreach ($opponent in $Opponents) {
                $isRandom = ($random -contains $aiName) -or ($random -contains $opponent)
                $isKnownGap = (-not $Strict) -and (($knownGaps -contains $aiName) -or ($knownGaps -contains $opponent))
                $isMinimax = $minimax -contains $aiName
                if ($isMinimax -and ($minimaxMapFiles -notcontains $map)) {
                    continue
                }
                $caseCycles = if ($isMinimax -and $MinimaxCycles -gt 0) {
                    [Math]::Min($Cycles, $MinimaxCycles)
                } else {
                    $Cycles
                }
                $caseIndex++
                $caseStart = Get-Date
                $label = "$aiName vs $opponent $([IO.Path]::GetFileName($map)) seed=$seed"
                Write-Host ("[{0}/{1}] {2} ... " -f $caseIndex, $total, $label) -NoNewline
                $common = @($map, "1", "1", "$seed", "$caseCycles", "$ActionInterval", "$StateInterval", $aiName, $opponent)
                $javaOut = (& java -cp $JavaCp AiDump @common 2>$null) |
                    Where-Object { $_ -match '^(STATE|ACT|FINAL|ERROR)' }
                $javaExit = $LASTEXITCODE
                $rustOut = (& $RustDump @common 2>$null) |
                    Where-Object { $_ -match '^(STATE|ACT|FINAL|ERROR)' }
                $rustExit = $LASTEXITCODE
                $diff = Compare-Output $javaOut $rustOut
                $caseSeconds = ((Get-Date) - $caseStart).TotalSeconds
                $elapsedSeconds = ((Get-Date) - $scriptStart).TotalSeconds
                $etaSeconds = if ($caseIndex -gt 0) {
                    ($elapsedSeconds / $caseIndex) * ($total - $caseIndex)
                } else {
                    0
                }
                $progressSuffix = "{0:N1}s, elapsed {1}, eta {2}" -f $caseSeconds,
                    (Format-Duration $elapsedSeconds), (Format-Duration $etaSeconds)
                if ($isKnownGap) {
                    if ($javaExit -ne 0 -or $rustExit -ne 0 -or $diff -ge 0) {
                        $known++
                        $knownCases += $label
                        Write-Host ("KNOWN ({0}; first diff line {1})" -f $progressSuffix, $diff)
                    } else {
                        Write-Host ("KNOWN-PASS ({0})" -f $progressSuffix)
                    }
                    continue
                }
                if ($isRandom) {
                    if ($javaExit -ne 0 -or $rustExit -ne 0 -or $diff -ge 0) {
                        $smoke++
                        Write-Host ("SMOKE ({0}; first diff line {1})" -f $progressSuffix, $diff)
                    } else {
                        Write-Host ("SMOKE-PASS ({0})" -f $progressSuffix)
                    }
                    continue
                }
                if ($javaExit -ne 0 -or $rustExit -ne 0 -or $diff -ge 0) {
                    $failed++
                    $failedCases += $label
                    Write-Host ("FAIL ({0}; first diff line {1}, java exit {2}, rust exit {3})" -f
                        $progressSuffix, $diff, $javaExit, $rustExit)
                    $start = [Math]::Max(0, $diff - 3)
                    $end = [Math]::Min([Math]::Max($javaOut.Count, $rustOut.Count) - 1, $diff + 3)
                    for ($i = $start; $i -le $end; $i++) {
                        $j = if ($i -lt $javaOut.Count) { $javaOut[$i] } else { "<missing>" }
                        $r = if ($i -lt $rustOut.Count) { $rustOut[$i] } else { "<missing>" }
                        Write-Host ("  {0,4} J: {1}" -f $i, $j)
                        Write-Host ("  {0,4} R: {1}" -f $i, $r)
                    }
                } else {
                    Write-Host ("PASS ({0})" -f $progressSuffix)
                }
            }
        }
    }
}
} finally {
    foreach ($entry in @(
        @("AI_AHTN_ITERATIONS", $previousAhtnIterations),
        @("AI_PUPPET_ITERATIONS", $previousPuppetIterations),
        @("AI_PUPPET_PLAN_PLAYOUTS", $previousPuppetPlanPlayouts),
        @("AI_MINIMAX_LOOKAHEAD", $previousMinimaxLookahead),
        @("AI_MINIMAX_ITERATIONS", $previousMinimaxIterations),
        @("AI_MINIMAX_ABCD_DEPTH", $previousMinimaxAbcdDepth),
        @("AI_MINIMAX_ABCD_PLAYOUT", $previousMinimaxAbcdPlayout),
        @("AI_IDRTMINIMAX_HORIZON", $previousIdrtMinimaxHorizon),
        @("AI_PGS_ITERATIONS", $previousPgsIterations),
        @("AI_PGS_LOOKAHEAD", $previousPgsLookahead),
        @("AI_PGS_I", $previousPgsI),
        @("AI_PGS_R", $previousPgsR),
        @("AI_ISOLATE_UNIT_IDS", $previousIsolateUnitIds)
    )) {
        $name = $entry[0]
        $value = $entry[1]
        if ($null -eq $value) {
            Remove-Item "Env:\$name" -ErrorAction SilentlyContinue
        } else {
            Set-Item "Env:\$name" $value
        }
    }
}

$wallSeconds = ((Get-Date) - $scriptStart).TotalSeconds
$avgSeconds = if ($caseIndex -gt 0) { $wallSeconds / $caseIndex } else { 0 }
Write-Host ("AI mode=$Mode cases=$total exact_failures=$failed known_gap_differences=$known random_smoke_differences=$smoke elapsed={0} avg={1:N2}s/case" -f
    (Format-Duration $wallSeconds), $avgSeconds)
if ($known -gt 0) {
    Write-Host ("known gaps: " + ($knownCases -join ", "))
}
if ($failed -gt 0) {
    Write-Host ("failing: " + ($failedCases -join ", "))
    exit 1
}
if ($known -gt 0) {
    Write-Host "RESULT: PASS (with known simplified-controller gaps; use -Strict to fail)"
} else {
    Write-Host "RESULT: PASS"
}
