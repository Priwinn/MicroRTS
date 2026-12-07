# microRTS Rust Core — Performance Report

Measured on the migration branch `rust-migration/deepseekV41Flash-1017`.

## Environment

| Item | Value |
| --- | --- |
| CPU | 12th Gen Intel Core i7-12700K (12 cores / 20 threads) |
| OS | Windows 11 Pro 10.0.26200 |
| Java | OpenJDK 21.0.6 LTS (Temurin) |
| Rust | rustc 1.100.1 |
| Build | Rust `--release` (`opt-level=3`, fat LTO, 1 codegen unit) |
| Workload | Single-threaded, deterministic policy, same map/UTT/policy on both sides |

## Results

Representative run of `rust/scripts/benchmark.ps1`:

| Workload | Java (ns/op) | Rust (ns/op) | Rust speedup |
| --- | ---: | ---: | ---: |
| Map load, 32×32 BWDistantResources | 420,216 | 48,361 | **8.69×** |
| GameState clone | 766.6 | 167.7 | **4.57×** |
| Legal actions, all owned units | 1,532.6 | 941.0 | **1.63×** |
| Full vector observation (both players) | 3,236.7 | 2,044.9 | **1.58×** |
| Partial vector observation (both players) | 11,077.6 | 8,708.2 | **1.27×** |
| `issueSafe` + `cycle` step | 13,326.8 | 2,850.0 | **4.68×** |
| Full match, basesWorkers8x8 | 9,517.3 | 2,033.5 | **4.68×** |
| Full match, BWDistantResources32x32 | 22,587.7 | 4,785.2 | **4.72×** |
| Full match, GardenOfWar64x64 | 15,175.5 | 4,570.5 | **3.32×** |

The match numbers vary with JVM JIT state and host turbo; the engine microbenchmarks
(clone, unit actions, observations, step) are stable across repeated runs. Rust was faster
on every measured workload in every run after the observation cache was added.

## Method

- Java: `-Xms`/`-Xmx` defaults for the benchmark, JVM warmed by the same measured operation
  before timing (10% of iterations), best of three timed repetitions.
- Rust: release binary, same warmup and best-of-three structure.
- Both drivers use the same deterministic splitmix action policy, the same map, UTT
  version 1 and conflict policy 1. No AI randomness or file I/O is inside the timed loops.
- `clone` and observations are measured on a mid-game state prepared by advancing
  `BWDistantResources32x32` for 300 cycles.
- Observation benchmarks use the cached, zero-copy accessor on the Rust side; Java's
  `getVectorObservation` also returns a reference to a cached array. Both recompute the
  feature values on every call.
- Full-match workloads run 5 matches on 8×8/32×32 and 3 matches on 64×64, capped at
  2,000/3,000 cycles.

## Why Rust is faster here

- Terrain is shared through `Arc` on clone instead of Java's object graph traversal.
- The unit type table is shared through `Arc`; no strings or type lists are copied per clone.
- Assignments live in an insertion-ordered `Vec`, and units are contiguous values, so clone
  and iteration are cache-friendly.
- Observation tensors are cached per player and refilled in place; wall rows use
  `copy_from_slice` (memcpy), matching Java's `System.arraycopy`.
- Legal action generation reuses the adjacent-unit scan instead of rescanning the unit list
  for every production direction.
- The release profile uses fat LTO and a single codegen unit.

## Reproduce

```powershell
cd rust
powershell -ExecutionPolicy Bypass -File scripts/benchmark.ps1
```

The script compiles the Java core and benchmark, builds the Rust release benchmark, and
prints the comparison table. It does not include JVM startup time.
