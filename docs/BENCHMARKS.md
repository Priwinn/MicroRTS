# Phase 4 benchmark report

## Method

Both runtimes play the **same deterministic game**: the map, UTT version, conflict
policy and three seeds are fixed; both AIs enumerate the valid player actions with
the Java generator's ordering and pick an action with a bit-exact `java.util.Random`.
Both use `issueSafe` + `cycle` exactly as Java's `rts.Game` main loop does.

Before comparing throughput, the final state fingerprint must match. The expected
fingerprints are committed in `rust/golden/bench.txt` and verified by
`rust/tests/bench_parity.rs`, so a speed number can only be quoted for an
equivalent run.

Commands (from the repository root):

```sh
# Java
javac -cp "lib/*;src" -d /tmp/equiv tools/equivalence/*.java
java -cp "lib/*;src;/tmp/equiv" EquivalenceBench maps/barricades24x24.xml 1 1 500 12345 111 222

# Rust (release profile: opt-level 3, LTO, single codegen unit)
cd rust && cargo build --release --bin bench && cd ..
rust/target/release/bench maps/barricades24x24.xml 1 1 500 12345 111 222
```

Append `profile` as an 8th argument to the Rust binary for a breakdown
(action generation / issue / cycle). Equivalence tests: `cd rust && cargo test --all-targets`.

## Environment

* CPU: 12th Gen Intel(R) Core(TM) i7-12700K
* OS: Windows 11 (build 26200), 32 GB RAM
* JDK: OpenJDK Temurin 21.0.6 (server JIT, default settings)
* Rust: 1.100.1, release profile with `lto = true`, `codegen-units = 1`

## Results (single measured run, ns per simulated frame)

| Workload | Java | Rust | Speedup | Fingerprint match |
|---|---:|---:|---:|:---:|
| `barricades24x24.xml`, v1, policy 1, 500 frames | 881,357 | 244,573 | **3.60×** | yes |
| `melee14x12Mixed18.xml`, v2, policy 1, 400 frames | 1,963,796 | 507,282 | **3.87×** | yes |
| `basesWorkers32x32A.xml`, v1, policy 1, 300 frames | 99,984 | 14,202 | **7.04×** | yes |

Larger maps with many free units exercise action enumeration hardest; that is
where the Rust port wins most. On small workloads both runtimes are dominated by
startup/JIT and are within noise of each other.

## Why Rust is faster

1. **Stable unit slots + occupancy grid**: `unit_at` is O(1), while Java linearly
   scans `LinkedList<Unit>` for every neighbour lookup during action generation.
2. **No per-candidate allocation in enumeration**: the conflict check runs
   against a reusable `ResourceUsage` buffer and only the chosen action is
   materialized. Java allocates a `PlayerAction`, a `LinkedList` and a
   `ResourceUsage` for every valid candidate.
3. **No per-action cache/boxing**: `UnitAction` is a small copyable struct; Java
   allocates an object (and a memoized `ResourceUsage`) per generated action.
4. **No GC pauses**: all buffers are reused within a frame.

All of these preserve the observable behaviour: the golden replay suite compares
action lists, issued actions, winners and state fingerprints frame by frame.
