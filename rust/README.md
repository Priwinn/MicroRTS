# MicroRTS Rust Core

This crate is the headless Rust port of MicroRTS's game model and rules. The Java tree remains the reference implementation and continues to own the GUI, AI/search packages, DSL tools, and socket/JNI integrations.

## Build and tests

From the repository root:

```shell
cargo test --manifest-path rust/Cargo.toml
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
```

Tests load every checked-in XML map, compare a deterministic game replay frame-by-frame with Java output, verify Java A* path distances/first-action tie-breaks, compare legal action ordering and full/partial observation tensors, and import Java-produced state JSON.

## Headless CLI

```shell
cargo run --release --manifest-path rust/Cargo.toml -- map-info maps/8x8/basesWorkers8x8.xml
cargo run --release --manifest-path rust/Cargo.toml -- simulate maps/8x8/basesWorkers8x8.xml 5000
cargo run --release --manifest-path rust/Cargo.toml -- snapshot maps/8x8/basesWorkers8x8.xml
cargo run --release --manifest-path rust/Cargo.toml -- bench maps/8x8/basesWorkers8x8.xml 100000
cargo run --release --manifest-path rust/Cargo.toml -- bench-safe maps/8x8/basesWorkers8x8.xml 100000 200000 7
cargo run --release --manifest-path rust/Cargo.toml -- bench-path maps/chambers32x32.xml 20000 5000 7
```

`simulate` issues validated one-frame no-ops to idle units; `bench` uses the same deterministic workload through `issue`, and `bench-safe` uses the actual Java `Game` loop's `issueSafe` path. `bench-path` repeatedly queries A* from the first player-owned worker to free cells in row-major order. These workloads exclude AI decision time and map parsing.

## Java comparison and measured results

The paired reference runner is `rust/reference/EngineBenchmark.java`. Compile it with the Java sources and bundled dependencies, then run `microrts.migration.EngineBenchmark` with matching arguments. For example (Windows classpath syntax; use `:` instead of `;` on Unix):

```shell
javac -cp "lib/*;src" -sourcepath src -d bin rust/reference/EngineBenchmark.java
java -cp "lib/*;bin" microrts.migration.EngineBenchmark simulation-safe maps/chambers32x32.xml 100000 200000 7
```

Recorded on Windows 10.0.26200, Intel Core i7-12700K, Rust 1.100.1 release, OpenJDK 21.0.6. Each rate is the median of seven samples after the stated warmup; simulation samples run 100,000 frames after a 200,000-frame warmup, and path samples run 20,000 A* queries after 5,000 warmups.

| Workload | Map | Java median (range)/s | Rust median (range)/s | Rust speedup |
| --- | --- | ---: | ---: | ---: |
| `issueSafe` simulation (6 units) | 8x8 bases/workers | 1.88M (1.18–1.94M) ticks | 4.53M (4.48–4.57M) ticks | 2.41x |
| `issueSafe` simulation (18 units) | 32x32 chambers | 1.25M (0.91–1.30M) ticks | 4.41M (4.36–4.47M) ticks | 3.53x |
| Direct `issue` diagnostic | 8x8 bases/workers | 4.66M (1.84–4.97M) ticks | 4.32M (3.88–4.41M) ticks | 0.93x |
| Direct `issue` diagnostic | 32x32 chambers | 3.60M (1.98–3.76M) ticks | 4.27M (4.01–4.38M) ticks | 1.19x |
| A* path query | 8x8 bases/workers | 1.23M (0.77–1.28M) queries | 5.42M (5.04–5.56M) queries | 4.41x |
| A* path query | 32x32 chambers | 0.17M (0.13–0.18M) queries | 0.42M (0.42–0.44M) queries | 2.43x |

The checked-in Java `Game` loop uses `issueSafe`, and that production-like workload exceeds the 2x target on both map sizes. The direct-issue measurements remain visible as a diagnostic and show no speedup on the small map; no parity checks or game rules were weakened to obtain the `issueSafe` result.

## Rust API sketch

```rust
use microrts_core::{GameState, PhysicalGameState, UnitTypeTable};

let unit_types = UnitTypeTable::new();
let map = PhysicalGameState::load("maps/8x8/basesWorkers8x8.xml", &unit_types)?;
let mut state = GameState::new(map, unit_types);
state.cycle()?;
# Ok::<(), microrts_core::EngineError>(())
```

The crate provides deterministic version-1 defaults, explicit-seed Java-compatible randomness for stochastic rules, safe action issue, resource-aware joint-action enumeration, full and partial vector observations, XML map loading, JSON state/action interoperability, BFS, and Java-tie-compatible A*.
