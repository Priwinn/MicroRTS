# Unified branch performance

Branch: `rust-migration/unified-core`.
Evaluated against Java `master` (`72f2fd9`) and the three migration heads in
[`BRANCH_COMPARISON.md`](../migration/BRANCH_COMPARISON.md).

Environment: Windows 11 26200, Intel Core i7-12700K, 32 GB RAM, OpenJDK
21.0.6 (Temurin), Rust 1.100.1. All Rust builds use the checked-in release
profile (fat LTO, one codegen unit). Java was warmed before timing.

The "step" numbers are medians of three process-level medians; each process uses
5 measured repeats after warmup. This helps with the turbo/thermal variance
visible on the small maps. Microbenchmarks are best-of-three release runs.

## Environment step (ns/frame, lower is better)

The common policy enumerates legal actions, excludes production and reserved
movement targets, selects with the same splitmix64 policy on both sides,
`issueSafe`s both players and calls `cycle`. `unified` uses the base DSV4 core.

| Map (units) | Java | GPT6 | Hy4 | DSV4 | Unified |
|---|---:|---:|---:|---:|---:|
| 8x8 basesWorkers (6) | 2,481 | 296 (8.4x) | 460 (5.4x) | 334 (7.4x) | **330 (7.5x)** |
| 32x32 chambers (18) | 4,515 | **455 (9.9x)** | 820 (5.5x) | 537 (8.4x) | 557 (8.1x) |
| 32x32 BWDistant (16) | 755 | **435 (1.73x)** | 710 (1.06x) | 515 (1.47x) | 514 (1.47x) |
| 24x24 barricades (20) | 7,800 | **1,263 (6.18x)** | 1,821 (4.28x) | 1,692 (4.61x) | 1,631 (4.78x) |
| 14x12 melee (36) | 37,388 | **8,050 (4.64x)** | 7,302 (5.12x)* | 9,488 (3.94x) | 9,619 (3.89x) |

*Hy4 still panics at frame 1,300 in this scenario; its number is from a
1,000-frame run.

GPT6 remains the fastest pure step implementation. The unified branch is
essentially the DSV4 step performance, with small improvements on 8x8 and
barricades, and it does not inherit the Hy4 crash.

## Pure `issueSafe` + `cycle` (ns/frame)

| Map (units) | Java | GPT6 | Hy4 | DSV4 | Unified |
|---|---:|---:|---:|---:|---:|
| 8x8 (6) | 724 | **245 (2.95x)** | 821 (0.88x) | 675 (1.07x) | 635 (1.14x) |
| 32x32 BWDistant (16) | 1,116 | **274 (4.08x)** | 1,079 (1.03x) | 832 (1.34x) | 806 (1.38x) |
| 32x32 chambers (18) | 963 | **301 (3.20x)** | 1,114 (0.86x) | 724 (1.33x) | 697 (1.38x) |

This is the least favorable workload for the base branch and the unified
branch. GPT6 is still the clear winner when action generation is removed.

## Microbenchmarks (32x32 BWDistantResources, ns/op)

| Operation | Java | GPT6 | Hy4 | DSV4 | Unified |
|---|---:|---:|---:|---:|---:|
| Map load | 218,117 | 42,112 (5.2x) | 56,122 (3.9x) | 42,753 (5.1x) | 42,796 (5.1x) |
| `GameState` clone | 270.5 | 847.5 (0.32x) | 871.8 (0.31x) | 99.7 (2.71x) | **100.4 (2.69x)** |
| Legal-action sweep | 789.8 | 676.3 (1.17x) | 459.8 (1.72x) | 177.2 (4.46x) | **177.8 (4.44x)** |
| Full observation | 2,188 | 13,018 (0.17x) | **998 (2.19x)** | 1,513 (1.45x) | 1,524 (1.44x) |
| Partial observation | 4,245 | 9,728 (0.44x) | **813 (5.22x)** | 3,211 (1.32x) | 3,247 (1.31x) |
| Full observation, flat | 2,188 | n/a | 998 (2.19x) | n/a | **731 (3.0x)** |
| Partial observation, flat | 4,245 | n/a | 813 (5.22x) | n/a | **1,721 (2.5x)** |

The flat observation path is the Hy4 idea adopted here. It is 2.1x faster than
the unified branch's nested full observation and 1.9x faster on partial
observations. Hy4's flat partial observation is still the fastest overall
(813 ns vs 1,721 ns), so visibility computation remains a possible follow-up.

## Pathfinding (only GPT6 and unified)

| Map | Java | GPT6 | Unified |
|---|---:|---:|---:|
| 8x8 basesWorkers | 1.16M q/s | 5.23M q/s (4.5x) | **5.85M q/s (5.0x)** |
| 32x32 BWDistant | 0.191M q/s | 0.351M q/s (1.8x) | **0.388M q/s (2.0x)** |

The unified pathfinder is the GPT6 algorithm adapted to the DSV4 unit/slot
model, including the 600-row Java A* tie-break fixture. It is slightly faster
than the GPT6 implementation on this host.

## Branch-native benchmark

`rust/scripts/benchmark.ps1` (the base branch's production-oriented benchmark)
on the unified branch:

| Workload | Speedup vs Java |
|---|---:|
| Map load, 32x32 | 7.43x |
| `GameState` clone | 7.07x |
| Legal actions | 7.62x |
| Full observation | 1.74x |
| Partial observation | 1.43x |
| `issueSafe` + `cycle` step | 3.81x |
| Full matches 8x8 / 32x32 / 64x64 | 7.27x / 6.25x / 5.24x |

These are higher than the common step numbers because the native benchmark
includes production, larger action spaces and full matches rather than the
filtered common policy.

## Equivalence and tests

- `cargo test --release`: **46 tests pass** (40 base + 3 pathfinding + 2 flat
  observation parity + 1 combat-cycle regression).
- `rust/scripts/differential.ps1 -CheckObservations`: **108/108** state cases,
  **36/36** observation cases, **0** interop failures.
- `rust/scripts/differential.ps1 -Full -SkipBuild`: **1,260/1,260** state
  cases and **0** interop failures.
- `rust/scripts/action_diff.ps1`: **420/420** action-order cases.
- `combat_cycle_regression`: 2,000-frame `melee14x12Mixed18.xml` digest equals
  Java (`6019503509181922451`) after unit deaths. This specifically covers the
  Java "ready action still executes after the unit dies" quirk that crashes
  Hy4 at frame 1,300.
- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` pass.

## Reproduce

```powershell
# All workloads and microbenchmarks
powershell -ExecutionPolicy Bypass -File rust/scripts/common_bench.ps1 `
  -Map maps/BWDistantResources32x32.xml -Frames 100000 -Warmup 20000 -Repeats 5

# Pathfinding and flat observations
rust\target\release\microrts-bench.exe pathfinding
rust\target\release\microrts-bench.exe observation_flat

# Java differentials
powershell -ExecutionPolicy Bypass -File rust/scripts/differential.ps1 -CheckObservations
powershell -ExecutionPolicy Bypass -File rust/scripts/differential.ps1 -Full -SkipBuild
powershell -ExecutionPolicy Bypass -File rust/scripts/action_diff.ps1
```
