# Rust migration branch comparison

Compared heads:

| Branch | Head |
|---|---|
| `rust-migration/GPT6Luna-OC` | `708a46f` |
| `rust-migration/Hy4-Flash` | `0f5fd13` |
| `rust-migration/deepseekV41Flash-1017` | `fa87e06` |

`rust-migration/deepseekV41Flash-test` was excluded.

Measurements were taken on Windows 11 26200, Intel Core i7-12700K, 32 GB RAM,
OpenJDK 21.0.6 (Temurin), Rust 1.100.1. All Rust crates were built with the
release profile checked in by each branch. Java was warmed before timing.

## Method

Two workloads are used:

- **Step**: for every idle unit, enumerate Java-ordered legal actions, exclude
  production and already-reserved movement targets, choose an action with the
  same splitmix64 `(seed, time, player, unitId)` policy in Java and Rust,
  `issueSafe` both players, then `cycle`. The final state digest covers time,
  winner, player resources, unit order/IDs/types/positions/HP/carrying and
  pending assignment action/issue-time.
- **No-op**: the same loop, but issue `TYPE_NONE(duration=1)` to every idle
  unit. This isolates scheduling and `cycle`.

Microbenchmarks use 32x32 `BWDistantResources32x32.xml`. Observation numbers
are per call, medians of repeated release runs.

## Step results (ns/frame)

| Map (units) | Java | GPT6 | Hy4 | DSV4 |
|---|---:|---:|---:|---:|
| 8x8 basesWorkers (6) | 2.85 us | 0.314 us (9.1x) | 0.496 us (5.7x) | 0.380 us (7.5x) |
| 32x32 chambers (18) | 5.87 us | 0.463 us (12.7x) | 0.838 us (7.0x) | 0.681 us (8.6x) |
| 32x32 BWDistant (16) | 0.78 us | 0.460 us (1.7x) | 0.842 us (0.93x) | 0.602 us (1.3x) |
| 24x24 barricades (20) | 9.22 us | 1.39 us (6.6x) | 1.88 us (4.9x) | 1.78 us (5.2x) |
| 14x12 melee (36) | 43.5 us | 9.39 us (4.6x) | 8.18 us* (5.3x) | 11.25 us (3.9x) |

*Hy4 completes a 1,000-frame run but panics at frame 1,300 in this scenario.

## No-op results (ns/frame)

| Map (units) | Java | GPT6 | Hy4 | DSV4 |
|---|---:|---:|---:|---:|
| 8x8 (6) | 572 | 236 (2.4x) | 818 (0.70x) | 710 (0.81x) |
| 32x32 BWDistant (16) | 1,014 | 259 (3.9x) | 976 (1.04x) | 827 (1.23x) |
| 32x32 chambers (18) | 836 | 305 (2.7x) | 1,035 (0.81x) | 734 (1.14x) |

## Microbenchmarks (32x32, ns/op)

| Operation | Java | GPT6 | Hy4 | DSV4 |
|---|---:|---:|---:|---:|
| Map load | 227,000 | 58,800 (3.9x) | 62,800 (3.6x) | 51,800 (4.4x) |
| `GameState` clone | 281 | 962 (0.29x) | 1,004 (0.28x) | 113 (2.5x) |
| Legal-action sweep | 766 | 704 (1.09x) | 492 (1.56x) | 205 (3.7x) |
| Full observation | 2,207 | 13,964 (0.16x) | 1,048 (2.1x) | 1,732 (1.3x) |
| Partial observation | 4,337 | 10,329 (0.42x) | 814 (5.3x) | 3,518 (1.2x) |

Observation data layouts differ: GPT6 returns newly allocated nested vectors,
Hy4 returns flat planes, DSV4 returns a cached nested observation.

## Pathfinding

Only GPT6 has a Rust pathfinder.

| Map | Java | GPT6 | Speedup |
|---|---:|---:|---:|
| 8x8 basesWorkers | 1.16M queries/s | 5.23M queries/s | 4.5x |
| 32x32 BWDistant | 0.191M queries/s | 0.351M queries/s | 1.8x |

## Equivalence findings

- All checked-in tests pass: GPT6 33/33, Hy4 12/12, DSV4 40/40.
- Common step digests matched Java on five maps for GPT6 and DSV4, including
  10,000-frame 8x8, 20,000-frame 32x32 and 2,000-frame melee runs.
- Hy4 panicked deterministically at frame 1,300 on `melee14x12Mixed18.xml`
  (`src/engine.rs:592`). Its own benchmark also panics with 2,000 or 5,000
  frames. Cause: `cycle()` collects ready assignment slots, then an earlier
  ready attack kills a unit whose assignment is removed; the collected slot is
  later unwrapped. Java executes the already-collected action in this case.
- DSV4 has the broadest differential evidence (1,260 state cases, 420 action
  cases, 140-map observations). Hy4 has 8 Java-generated golden scenarios and
  golden-regeneration CI, but its map test only loads two maps. GPT6 has a
  333-frame replay and 600 Java A* cases, plus an all-map load test.

## Feature summary

| Capability | GPT6 | Hy4 | DSV4 |
|---|---|---|---|
| Pathfinding | A*/BFS | No | No |
| JSON state/actions | Yes | No | Yes |
| XML/JSON trace I/O | No | No (in-memory only) | Yes |
| Headless game + AIs | No | Seeded controller | Random, biased, passive |
| Rust CI | fmt/clippy/test/build | test + golden regen | No |
| External dependencies | roxmltree, serde_json | None | roxmltree, serde_json |
| Rust source size | ~4.3k LOC | ~3.0k LOC | ~6.4k LOC |

## Interpretation

No single branch dominates every workload. GPT6 has the fastest core step and
the only pathfinder, but its clone and observation paths are much slower than
Java and it lacks the environment-facing AI/trace/serialization layer. Hy4 is
lean and has the best observation/action-generation microbenchmarks, but the
combat panic blocks its equivalence claim. DSV4 is the most complete and its
clone/action generation are strongest, but it lacks pathfinding and Rust CI.

The unified branch therefore starts from DSV4 and adds GPT6's pathfinder,
Hy4-style flat observations, a combat regression test, and Rust CI.
