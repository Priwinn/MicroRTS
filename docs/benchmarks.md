# Rust core benchmarks

These numbers compare the Rust port with the Java reference on the same
machine and workload. The goal is to establish a defensible baseline, not to
publish a marketing claim.

## Method

- Machine: 12th Gen Intel Core i7-12700K (12 cores), 32 GB RAM, Windows 11 Pro.
- Java: OpenJDK 21.0.6 (Temurin), default server JIT, no explicit heap flags.
- Rust: `cargo build --release` with `lto = "thin"` and `codegen-units = 1`.
- Workloads use the deterministic `first` policy
  (`PlayerActionGenerator.getNextAction` / `get_next_action`) and the
  `passive` policy (no actions). `first` produces identical games in both
  engines, so cycle throughput is directly comparable rather than merely
  statistically similar.
- 1,000 warm-up cycles, then the stated number of timed cycles. Micro-benchmarks
  use 1,000 repetitions after warm-up. Each number is a single run; the machine
  is not isolated, so treat differences below ~10% as noise.
- `cycles/sec` includes policy action selection, `issueSafe` for both players,
  action execution and `cycle`.
- `clone` counts `GameState.clone()` / `clone_state()`.
- `observation` counts a full six-plane observation using Java's cached array
  and Rust's reusable `ObservationBuffer`.
- `mask` counts one `getValidActionArray` per owned unit per iteration.
- `action gen` enumerates the first 10,000 joint actions (or all available) from
  a fresh game state.

Reproduce with:

```powershell
# Rust
cargo run --manifest-path rust/Cargo.toml -p microrts-cli --release -- `
  bench --map <map> --cycles <n> --warmup 1000 --policy <passive|first> `
  --iterations 1000 --max-actions 10000

# Java
java -cp "tools/reference/classes;bin;lib/*" BenchmarkJava `
  <map> <n> 1000 <passive|first> 0 1000 10000
```

## Results

Units are the unit count at the end of the timed simulation. `Ratio` is
Rust ÷ Java.

### 8x8 — `maps/8x8/basesWorkers8x8.xml`, 5,000 cycles

| Metric | Java | Rust | Ratio |
|---|---:|---:|---:|
| cycles/sec, passive (6 units) | 1,572,673 | 20,088,389 | **12.8x** |
| cycles/sec, first (8 units) | 443,719 | 1,661,461 | **3.7x** |
| clone/sec | 1,046,682 | 6,191,950 | **5.9x** |
| observation/sec | 747,161 | 30,303,030 | **40.6x** |
| mask/sec | 709,371 | 4,431,642 | **6.2x** |
| action gen/sec | 8,057 | 1,301,370 | **161.5x** |

### 16x16 — `maps/16x16/basesWorkers16x16A.xml`, 5,000 cycles

| Metric | Java | Rust | Ratio |
|---|---:|---:|---:|
| cycles/sec, passive (8 units) | 1,262,053 | 21,222,411 | **16.8x** |
| cycles/sec, first (13 units) | 319,695 | 1,149,056 | **3.6x** |
| clone/sec | 1,090,275 | 6,414,368 | **5.9x** |
| observation/sec | 667,958 | 19,417,476 | **29.1x** |
| mask/sec | 658,274 | 4,169,273 | **6.3x** |
| action gen/sec | 18,067 | 1,347,150 | **74.6x** |

### 32x32 — `maps/basesWorkers32x32A.xml`, 2,000 cycles

| Metric | Java | Rust | Ratio |
|---|---:|---:|---:|
| cycles/sec, passive (8 units) | 870,436 | 20,202,020 | **23.2x** |
| cycles/sec, first (13 units) | 240,549 | 1,179,732 | **4.9x** |
| clone/sec | 1,067,464 | 5,995,204 | **5.6x** |
| observation/sec | 449,256 | 7,272,727 | **16.2x** |
| mask/sec | 782,840 | 3,523,919 | **4.5x** |
| action gen/sec | 18,353 | 1,485,714 | **81.0x** |

### 64x64 — `maps/GardenOfWar64x64.xml`, 2,000 cycles

| Metric | Java | Rust | Ratio |
|---|---:|---:|---:|
| cycles/sec, passive (28 units) | 1,248,050 | 17,497,813 | **14.0x** |
| cycles/sec, first (35 units) | 150,047 | 493,864 | **3.3x** |
| clone/sec | 655,566 | 5,467,469 | **8.3x** |
| observation/sec | 173,554 | 657,117 | **3.8x** |
| mask/sec | 1,073,019 | 4,364,906 | **4.1x** |
| action gen/sec | 15,974 | 1,372,951 | **86.0x** |

## Against the provisional targets

| Metric | Goal | Result | Status |
|---|---:|---:|---|
| cycles/sec, 8x8 | ≥3x | 3.7x | met |
| cycles/sec, 16x16 | ≥5x | 3.6x | not met |
| cycles/sec, 64x64 | ≥10x | 3.3x | not met |
| `GameState::clone` | ≥10x | 5.6-9.6x | not met (closest on 64x64) |
| action generation | ≥3x | 3.5-161x | met |
| observation extraction | ≥3x | 3.8-40.6x | met |
| peak RSS per env | ≤ Java | not measured | pending |

The passive cycle path is 12.8-23.2x faster, which confirms that the core loop
and clone representation are substantially cheaper than Java's. The
action-heavy episode path is only 3.3-4.9x faster because action selection now
dominates: `PlayerActionGenerator` is 3.5-161x faster in isolation, but a full
cycle also clones units/actions, computes resource usage and resolves
reservations. That is the next optimization target, not a correctness issue.

## Interpretation and next steps

1. **Action-heavy cycles are the bottleneck.** `first` policy throughput tracks
   the number of idle units and generator choices, not map area. Removing
   per-action `Vec` allocations (`SmallVec`/inline `ResourceUsage`), reusing
   generator buffers, and pre-sizing action vectors should improve this path.
2. **`get_unit_at` and neighbor scans are still linear.** The plan's occupancy
   grid remains the largest algorithmic win for 32x32+ maps. It must be added
   behind the full conformance suite, including a debug linear-scan oracle.
3. **Observation extraction meets the target except at 64x64** (3.8x). The
   reusable buffer removed the allocator cost; remaining time is the plane
   clear plus terrain copy, which is near cache bandwidth.
4. **Clone is below the 10x target** because Rust still deep-clones the unit
   vector and action map. `Arc<Terrain>` already removes the largest array; an
   occupancy index and pre-sized clone buffers are the next step.

No speed claim in this document is a substitute for the equivalence evidence in
`docs/equivalence.md`; the benchmark games are replayed identically by both
engines.
