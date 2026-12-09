<#
.SYNOPSIS
  Rust-only A/B benchmark for AI optimization work.

.DESCRIPTION
  Runs one `ai_dump` binary repeatedly with the same fixed or 50 ms settings as
  `ai_benchmark.ps1`, and reports the median total AI time and MCTS runs/cycle.
  `-BotIterations N` forces fixed inner-search work for the bots that expose an
  iteration hook (Droplet, GuidedRojoA3N, Izanagi) instead of their wall-clock
  budgets.
  This script does not build anything: the caller builds the worktree binary
  first, then passes its path via -Binary. Keeping builds and runs serialized is
  intentional so optimization measurements are not polluted by parallel load.

.EXAMPLE
  ./scripts/ai_opt_bench.ps1 -Binary ./target/release/examples/ai_dump.exe `
      -Mode fixed -Ai @('ai.ahtn.AHTNAI') -Cycles 40 -Repeats 3
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Binary,
    [ValidateSet("fixed", "time50")]
    [string]$Mode = "fixed",
    [Parameter(Mandatory = $true)]
    [string[]]$Ai,
    [string[]]$Maps = @("maps/8x8/basesWorkers8x8.xml"),
    [int]$Cycles = 0,
    [int]$Seed = 12345,
    [int]$Warmup = 1,
    [int]$Repeats = 3,
    [int]$TimeoutSec = 300,
    [int]$AhtnPlayoutLookahead = -1,
    [int]$BotIterations = -1,
    [string]$OutFile = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$BinaryPath = (Resolve-Path $Binary).Path
if (-not (Test-Path $BinaryPath)) { throw "missing binary: $BinaryPath" }

function Resolve-Map([string]$Name) {
    if (Test-Path $Name) { return (Resolve-Path $Name).Path }
    $candidate = Join-Path $Root $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    $candidate = Join-Path (Join-Path $Root "maps") $Name
    if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    throw "map not found: $Name"
}

$mapFiles = $Maps | ForEach-Object { Resolve-Map $_ }
if ($Cycles -eq 0) {
    $Cycles = switch ($Mode) { "fixed" { 40 } "time50" { 20 } }
}

$previous = @{
    AI_TIME_BUDGET_MS = $env:AI_TIME_BUDGET_MS
    AI_AHTN_ITERATIONS = $env:AI_AHTN_ITERATIONS
    AI_AHTN_PLAYOUT_LOOKAHEAD = $env:AI_AHTN_PLAYOUT_LOOKAHEAD
    AI_BOT_ITERATIONS = $env:AI_BOT_ITERATIONS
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

function Invoke-Dump([string[]]$arguments) {
    $stdout = [IO.Path]::GetTempFileName()
    $stderr = [IO.Path]::GetTempFileName()
    try {
        $quoted = ($arguments | ForEach-Object { '"' + ($_ -replace '"', '\"') + '"' }) -join ' '
        $process = Start-Process -FilePath $BinaryPath -ArgumentList $quoted `
            -PassThru -NoNewWindow `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        if (-not $process.WaitForExit($TimeoutSec * 1000)) {
            $process.Kill()
            throw "timeout after ${TimeoutSec}s: $BinaryPath $($arguments -join ' ')"
        }
        return Get-Content $stdout
    } finally {
        Remove-Item $stdout, $stderr -Force -ErrorAction SilentlyContinue
    }
}

function Get-TotalMs([string[]]$lines) {
    $total = 0.0
    foreach ($line in $lines) {
        if ($line -match '^TIME\s+\d+\s+[01]\s+([0-9.]+)') {
            $total += [double]$Matches[1]
        }
    }
    return $total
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

function Get-Median([double[]]$values) {
    if ($values.Count -eq 0) { return $null }
    $sorted = @($values | Sort-Object)
    $middle = [int][Math]::Floor($sorted.Count / 2)
    if ($sorted.Count % 2 -eq 1) { return [double]$sorted[$middle] }
    return ([double]$sorted[$middle - 1] + [double]$sorted[$middle]) / 2.0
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
    if ($BotIterations -ge 0) {
        $env:AI_BOT_ITERATIONS = "$BotIterations"
    } else {
        Remove-Item Env:\AI_BOT_ITERATIONS -ErrorAction SilentlyContinue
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
    } else {
        Remove-Item Env:\AI_AHTN_ITERATIONS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PUPPET_ITERATIONS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PUPPET_PLAN_PLAYOUTS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_LOOKAHEAD -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_ITERATIONS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_ABCD_DEPTH -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_MINIMAX_ABCD_PLAYOUT -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_IDRTMINIMAX_HORIZON -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PGS_ITERATIONS -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PGS_LOOKAHEAD -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PGS_I -ErrorAction SilentlyContinue
        Remove-Item Env:\AI_PGS_R -ErrorAction SilentlyContinue
        $env:AI_TIME_BUDGET_MS = "50"
    }

    $rows = @()
    $index = 0
    $total = $Ai.Count * $mapFiles.Count
    foreach ($aiName in $Ai) {
        foreach ($map in $mapFiles) {
            $index++
            Write-Host ("[{0}/{1}] {2} {3} ..." -f $index, $total, $aiName, [IO.Path]::GetFileName($map)) -NoNewline
            $dumpArgs = @($map, "1", "1", "$Seed", "$Cycles", "1", "50", $aiName, $aiName)
            for ($w = 0; $w -lt $Warmup; $w++) {
                Invoke-Dump $dumpArgs | Out-Null
            }

            $samples = @()
            for ($repeat = 0; $repeat -lt $Repeats; $repeat++) {
                $lines = Invoke-Dump $dumpArgs
                $samples += [pscustomobject]@{
                    TotalMs = Get-TotalMs $lines
                    Runs = Get-RunsPerCycle $lines
                }
            }

            $times = @($samples | ForEach-Object { [double]$_.TotalMs })
            $runs = @($samples | Where-Object { $null -ne $_.Runs } | ForEach-Object { [double]$_.Runs })
            $row = [pscustomobject]@{
                Mode = $Mode
                AI = $aiName
                Map = [IO.Path]::GetFileName($map)
                Cycles = $Cycles
                Repeats = $Repeats
                MedianMs = [Math]::Round((Get-Median $times), 2)
                MinMs = [Math]::Round(($times | Measure-Object -Minimum).Minimum, 2)
                MaxMs = [Math]::Round(($times | Measure-Object -Maximum).Maximum, 2)
                MedianRunsPerCycle = if ($runs.Count -gt 0) { [Math]::Round((Get-Median $runs), 2) } else { $null }
            }
            $rows += $row
            $suffix = if ($null -ne $row.MedianRunsPerCycle) {
                " median {0:N2} ms, runs/cycle {1:N1}" -f $row.MedianMs, $row.MedianRunsPerCycle
            } else {
                " median {0:N2} ms" -f $row.MedianMs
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
