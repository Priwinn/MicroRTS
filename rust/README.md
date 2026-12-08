# MicroRTS Rust Core

This crate is the headless Rust port of MicroRTS's game model and rules. The Java tree remains the reference implementation and continues to own the GUI, AI/search packages, DSL tools, and socket/JNI integrations.

## Build and tests

From the repository root:

```shell
cargo test --manifest-path rust/Cargo.toml
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
```

Tests load every checked-in XML map, compare a deterministic game replay frame-by-frame with Java output, verify Java A* path distances/first-action tie-breaks, compare legal action ordering, and import Java-produced state JSON.

## Headless CLI

```shell
cargo run --release --manifest-path rust/Cargo.toml -- map-info maps/8x8/basesWorkers8x8.xml
cargo run --release --manifest-path rust/Cargo.toml -- simulate maps/8x8/basesWorkers8x8.xml 5000
cargo run --release --manifest-path rust/Cargo.toml -- snapshot maps/8x8/basesWorkers8x8.xml
cargo run --release --manifest-path rust/Cargo.toml -- bench maps/8x8/basesWorkers8x8.xml 100000
```

`simulate` issues validated one-frame no-ops to idle units; `bench` uses the same deterministic workload without the extra safe-issue validation pass. Neither command includes AI decision time.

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
