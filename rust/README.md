# microRTS Rust core

Rust port of the microRTS simulation environment (`src/rts` and `src/rts/units`).

```shell
cargo test --release
cargo run --release --bin microrts -- --map ../maps/8x8/basesWorkers8x8.xml --max-cycles 1000
```

Useful entry points:

- `microrts::GameState` — issue actions, cycle, clone, enumerate legal actions.
- `microrts::PartiallyObservableGameState` — per-player filtered state and 8-layer tensors.
- `GameState::get_vector_observation_flat` — optional `[feature][y*width+x]` fast path
  for reinforcement-learning loops (the Java-shaped nested API remains available).
- `microrts::AStarPathFinder` / `BfsPathFinder` — Java-tie-compatible pathfinding,
  including reserved-cell handling and the 600-case Java A* fixture.
- `microrts::Trace` — XML replay and recording.
- `microrts::Game` — headless match runner with `RandomAI`, `RandomBiasedAI`, `PassiveAI`.
- `examples/sim_dump.rs` — deterministic simulation dump used by differential tests.
- `scripts/differential.ps1` — compares the Rust engine with Java master.
- `scripts/action_diff.ps1` — compares legal-action ordering against Java.
- `scripts/benchmark.ps1` — base Java/Rust performance comparison.
- `scripts/common_bench.ps1` — cross-branch step/no-op/observation benchmark with
  a shared state digest.

See the repository docs:

- `docs/RUST_MIGRATION_PLAN.md`
- `docs/RUST_MIGRATION_STATUS.md`
- `docs/PERFORMANCE.md`
- `docs/BRANCH_COMPARISON.md`
- `docs/UNIFIED_MIGRATION_PLAN.md`
- `docs/UNIFIED_PERFORMANCE.md`
