# microRTS Rust core

Rust port of the microRTS simulation environment (`src/rts` and `src/rts/units`).

```shell
cargo test --release
cargo run --release --bin microrts -- --map ../maps/8x8/basesWorkers8x8.xml --max-cycles 1000
```

Useful entry points:

- `microrts::GameState` — issue actions, cycle, clone, enumerate legal actions.
- `microrts::PartiallyObservableGameState` — per-player filtered state and 8-layer tensors.
- `microrts::Trace` — XML replay and recording.
- `microrts::Game` — headless match runner with `RandomAI`, `RandomBiasedAI`, `PassiveAI`.
- `examples/sim_dump.rs` — deterministic simulation dump used by differential tests.
- `scripts/differential.ps1` — compares the Rust engine with Java master.
- `scripts/benchmark.ps1` — Java/Rust performance comparison.

See the repository docs:

- `docs/RUST_MIGRATION_PLAN.md`
- `docs/RUST_MIGRATION_STATUS.md`
- `docs/PERFORMANCE.md`
