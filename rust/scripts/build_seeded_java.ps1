<#
.SYNOPSIS
  Builds the non-original seeded-RNG Java classes used by native stochastic
  equivalence experiments.

.DESCRIPTION
  Compiles only rust/tools/java/seeded/src into
  rust/target/java-classes-seeded. The original src/ tree is never modified.
  Put java-classes-seeded before java-classes on the Java classpath to shadow
  the original classes.
#>
param(
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Classes = Join-Path $Root "rust\target\java-classes"
$SeededOut = Join-Path $Root "rust\target\java-classes-seeded"
$SeededSrc = Join-Path $Root "rust\tools\java\seeded\src"

if (-not $SkipBuild) {
    if (-not (Test-Path $Classes)) {
        throw "missing original Java classes: $Classes (run the normal build first)"
    }
    New-Item -ItemType Directory -Force $SeededOut | Out-Null
    $sources = Get-ChildItem $SeededSrc -Recurse -Filter *.java | ForEach-Object { $_.FullName }
    & javac -encoding UTF-8 -cp "$Classes;$Root\lib\*;$Root\src" -d $SeededOut @sources
    if ($LASTEXITCODE -ne 0) { throw "seeded javac failed" }
}
Write-Host "seeded classes: $SeededOut"
