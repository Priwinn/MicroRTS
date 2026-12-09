<#
.SYNOPSIS
  Round-robin evaluation of the Coac and Mayari faithful/fixed versions.

.DESCRIPTION
  Plays every unordered pair among CoacAI, CoacAIFixed, Mayari and MayariFixed,
  plus each of them against WorkerRush/LightRush/HeavyRush/RangedRush. Every
  pair is played on several map types with both side assignments per seed.

  Coac and Mayari are rule-based and do not implement AIWithComputationBudget,
  so no wall-clock budget is applied; their natural per-cycle behavior is used.

.EXAMPLE
  ./scripts/coac_mayari_eval.ps1 -Cycles 4000 -NumSeeds 2
#>
param(
    [string]$Binary = "",
    [int]$Cycles = 4000,
    [int]$UttVersion = 2,
    [int]$ConflictPolicy = 1,
    [int]$SeedStart = 12345,
    [int]$NumSeeds = 2,
    [int]$TimeoutSec = 600,
    [string]$MapFilter = "",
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
    $OutFile = Join-Path $Root "docs\ai\performance\data\coac_mayari_eval_games.csv"
}
$OutFilePath = [IO.Path]::GetFullPath($OutFile)

# Size-based cycle cap: 4000 up to 14x14, 5000 at 16x16, then +1000 per
# 8-cell size increase (24x24 -> 6000, 32x32 -> 7000).
function Get-CycleCap([string]$mapName) {
    if ($mapName -notmatch '(\d+)x(\d+)') { return $Cycles }
    $maxDim = [Math]::Max([int]$Matches[1], [int]$Matches[2])
    if ($maxDim -le 14) { return $Cycles }
    $steps = 1
    if ($maxDim -gt 16) { $steps += [int][Math]::Ceiling(($maxDim - 16) / 8.0) }
    return $Cycles + $steps * 1000
}

$maps = @(
    @{ Name = "8x8 bases"; Path = "maps/8x8/basesWorkers8x8.xml" },
    @{ Name = "8x8 obstacle"; Path = "maps/8x8/basesWorkers8x8Obstacle.xml" },
    @{ Name = "16x16 bases"; Path = "maps/16x16/basesWorkers16x16.xml" },
    @{ Name = "16x16 barracks"; Path = "maps/16x16/TwoBasesBarracks16x16.xml" },
    @{ Name = "14x12 melee"; Path = "maps/melee14x12Mixed18.xml" },
    @{ Name = "16x16 melee"; Path = "maps/16x16/melee16x16Mixed12.xml" },
    @{ Name = "24x24 bases"; Path = "maps/24x24/basesWorkers24x24.xml" },
    @{ Name = "32x32 bases"; Path = "maps/basesWorkers32x32A.xml" }
)
if ($MapFilter -ne "") {
    $maps = $maps | Where-Object { $_.Name -match $MapFilter -or $_.Path -match $MapFilter }
    if ($maps.Count -eq 0) { throw "map filter matched nothing: $MapFilter" }
}
foreach ($map in $maps) {
    $map.Path = if (Test-Path $map.Path) {
        (Resolve-Path $map.Path).Path
    } elseif (Test-Path (Join-Path $Root $map.Path)) {
        (Resolve-Path (Join-Path $Root $map.Path)).Path
    } else {
        throw "map not found: $($map.Path)"
    }
    $map.Cycles = Get-CycleCap $map.Name
}

$versions = @(
    @{ Name = "CoacAI"; Label = "Coac" },
    @{ Name = "CoacAIFixed"; Label = "CoacFixed" },
    @{ Name = "mayariBot.mayari"; Label = "Mayari" },
    @{ Name = "MayariFixed"; Label = "MayariFixed" }
)
$anchors = @(
    @{ Name = "ai.abstraction.WorkerRush"; Label = "WorkerRush" },
    @{ Name = "ai.abstraction.LightRush"; Label = "LightRush" },
    @{ Name = "ai.abstraction.HeavyRush"; Label = "HeavyRush" },
    @{ Name = "ai.abstraction.RangedRush"; Label = "RangedRush" }
)

$pairs = @()
for ($i = 0; $i -lt $versions.Count; $i++) {
    for ($j = $i + 1; $j -lt $versions.Count; $j++) {
        $pairs += @{ A = $versions[$i]; B = $versions[$j]; Kind = "version" }
    }
}
foreach ($version in $versions) {
    foreach ($anchor in $anchors) {
        $pairs += @{ A = $version; B = $anchor; Kind = "anchor" }
    }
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
foreach ($name in $envNames) { Remove-Item "Env:\$name" -ErrorAction SilentlyContinue }
$env:AI_ISOLATE_UNIT_IDS = "1"
$env:AI_TIMING = "1"
Write-Host "UTT version $UttVersion, conflict policy $ConflictPolicy"
Write-Host ("Cycle caps: " + (($maps | ForEach-Object { "$($_.Name)=$($_.Cycles)" }) -join ", "))

function Invoke-Match([string]$ai1, [string]$ai2, [string]$mapPath, [int]$seed, [int]$cycles) {
    $runArgs = @($mapPath, "$UttVersion", "$ConflictPolicy", "$seed", "$cycles", "1", "1000000", $ai1, $ai2)
    $stdout = [IO.Path]::GetTempFileName()
    $stderr = [IO.Path]::GetTempFileName()
    try {
        $quoted = ($runArgs | ForEach-Object { '"' + ($_ -replace '"', '\"') + '"' }) -join ' '
        $process = Start-Process -FilePath $BinaryPath -ArgumentList $quoted `
            -PassThru -NoNewWindow `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        if (-not $process.WaitForExit($TimeoutSec * 1000)) {
            $process.Kill()
            throw "timeout after ${TimeoutSec}s: $ai1 vs $ai2 on $mapPath seed=$seed"
        }
        $lines = Get-Content $stdout
        $err = Get-Content $stderr -ErrorAction SilentlyContinue
        $winner = -2
        $finalTime = $cycles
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
            throw "no FINAL line: $ai1 vs $ai2 on $mapPath seed=$seed`n$($err -join "`n")"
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
$pairSummary = @()
$seeds = @($SeedStart..($SeedStart + $NumSeeds - 1))
$totalGames = $maps.Count * $pairs.Count * $seeds.Count * 2
$gameIndex = 0
try {
    foreach ($map in $maps) {
        foreach ($pair in $pairs) {
            $aWins = 0; $bWins = 0; $draws = 0; $cycleSum = 0; $games = 0
            $pairLabel = "$($pair.A.Label) vs $($pair.B.Label)"
            foreach ($seed in $seeds) {
                foreach ($side in @(0, 1)) {
                    $gameIndex++
                    if ($side -eq 0) {
                        $ai1 = $pair.A.Name; $ai2 = $pair.B.Name; $aPlayer = 0
                    } else {
                        $ai1 = $pair.B.Name; $ai2 = $pair.A.Name; $aPlayer = 1
                    }
                    $result = Invoke-Match $ai1 $ai2 $map.Path $seed $map.Cycles
                    $outcome = "Draw"
                    if ($result.Winner -eq $aPlayer) {
                        $outcome = $pair.A.Label
                        $aWins++
                    } elseif ($result.Winner -eq (1 - $aPlayer)) {
                        $outcome = $pair.B.Label
                        $bWins++
                    } else {
                        $draws++
                    }
                    $games++
                    $cycleSum += $result.Cycles
                    $rows += [pscustomobject]@{
                        Map = $map.Name
                        CycleCap = $map.Cycles
                        Pair = $pairLabel
                        Kind = $pair.Kind
                        A = $pair.A.Label
                        B = $pair.B.Label
                        Seed = $seed
                        APlayer = $aPlayer
                        Winner = $result.Winner
                        Outcome = $outcome
                        Cycles = $result.Cycles
                        Actions = $result.Actions
                        TotalMs = [Math]::Round($result.TotalMs, 3)
                        Decisions = $result.Decisions
                    }
                    Write-Host ("[{0}/{1}] {2} | {3} seed={4} A=P{5}: {6} (cycle {7})" -f `
                        $gameIndex, $totalGames, $map.Name, $pairLabel, $seed, $aPlayer, `
                        $outcome, $result.Cycles)
                }
            }
            $pairSummary += [pscustomobject]@{
                Map = $map.Name
                Pair = $pairLabel
                Kind = $pair.Kind
                A = $pair.A.Label
                B = $pair.B.Label
                Games = $games
                AWins = $aWins
                BWins = $bWins
                Draws = $draws
                AWinRate = [Math]::Round($aWins / [Math]::Max($games, 1), 3)
                BWinRate = [Math]::Round($bWins / [Math]::Max($games, 1), 3)
                DrawRate = [Math]::Round($draws / [Math]::Max($games, 1), 3)
                AvgCycles = [Math]::Round($cycleSum / [Math]::Max($games, 1), 1)
            }
            Write-Host ("== {0} | {1}: A {2} - B {3} - draws {4}" -f `
                $map.Name, $pairLabel, $aWins, $bWins, $draws)
        }
    }

    $controllerRows = @()
    foreach ($row in $rows) {
        foreach ($side in @("A", "B")) {
            $controller = $row.$side
            $opponent = if ($side -eq "A") { $row.B } else { $row.A }
            $outcome = if ($row.Outcome -eq $controller) {
                "Win"
            } elseif ($row.Outcome -eq "Draw") {
                "Draw"
            } else {
                "Loss"
            }
            $opponentKind = if (@($versions | Where-Object { $_.Label -eq $opponent }).Count -gt 0) {
                "version"
            } else {
                "anchor"
            }
            $controllerRows += [pscustomobject]@{
                Map = $row.Map
                Controller = $controller
                Opponent = $opponent
                OpponentKind = $opponentKind
                Outcome = $outcome
            }
        }
    }

    $controllerSummary = @()
    foreach ($group in ($controllerRows | Group-Object { "$($_.Map)|$($_.Controller)" })) {
        $g = @($group.Group)
        $wins = [int]@($g | Where-Object { $_.Outcome -eq "Win" }).Count
        $losses = [int]@($g | Where-Object { $_.Outcome -eq "Loss" }).Count
        $draws = [int]@($g | Where-Object { $_.Outcome -eq "Draw" }).Count
        $games = [int]$g.Count
        $decisive = $wins + $losses
        $controllerSummary += [pscustomobject]@{
            Map = $g[0].Map
            Controller = $g[0].Controller
            Games = $games
            Wins = $wins
            Losses = $losses
            Draws = $draws
            WinRate = [Math]::Round($wins / [Math]::Max($games, 1), 3)
            DecisiveWinRate = if ($decisive -gt 0) { [Math]::Round($wins / $decisive, 3) } else { 0 }
        }
    }
    # Overall aggregate across maps.
    foreach ($group in ($controllerRows | Group-Object Controller)) {
        $g = @($group.Group)
        $wins = [int]@($g | Where-Object { $_.Outcome -eq "Win" }).Count
        $losses = [int]@($g | Where-Object { $_.Outcome -eq "Loss" }).Count
        $draws = [int]@($g | Where-Object { $_.Outcome -eq "Draw" }).Count
        $games = [int]$g.Count
        $decisive = $wins + $losses
        $controllerSummary += [pscustomobject]@{
            Map = "ALL"
            Controller = $g[0].Controller
            Games = $games
            Wins = $wins
            Losses = $losses
            Draws = $draws
            WinRate = [Math]::Round($wins / [Math]::Max($games, 1), 3)
            DecisiveWinRate = if ($decisive -gt 0) { [Math]::Round($wins / $decisive, 3) } else { 0 }
        }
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
$pairPath = [IO.Path]::ChangeExtension($OutFilePath, ".pairs.csv")
$controllerPath = [IO.Path]::ChangeExtension($OutFilePath, ".controllers.csv")
$pairSummary | Export-Csv -Path $pairPath -NoTypeInformation -Encoding UTF8
$controllerSummary | Export-Csv -Path $controllerPath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "Overall controller summary"
$controllerSummary | Where-Object { $_.Map -eq "ALL" } | Sort-Object DecisiveWinRate -Descending |
    Format-Table Controller,Games,Wins,Losses,Draws,WinRate,DecisiveWinRate -AutoSize
Write-Host "Games:       $OutFilePath"
Write-Host "Pairs:       $pairPath"
Write-Host "Controllers: $controllerPath"
