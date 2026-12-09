# Unified Rust migration plan

Status: implementation branch `rust-migration/unified-core`.
Base: `rust-migration/deepseekV41Flash-1017` at `fa87e06`.
Reference: Java `master` at `72f2fd9`.

This branch keeps the most complete existing Rust environment and adds the
pieces that were strongest in the other two migrations. It does not restyle or
rewrite the core for its own sake; every change must pass the existing Java
differential suite.

## Why this base

The three candidate branches were compared with a common Java/Rust benchmark
(see [`BRANCH_COMPARISON.md`](BRANCH_COMPARISON.md)).

- `deepseekV41Flash-1017` already has the widest verified surface: 1,260 state
  differential cases, 420 action-order cases, 140-map observations, XML/JSON
  interchange, traces, and a headless runner with baseline AIs.
- `GPT6Luna-OC` contributes the only Java-compatible A*/BFS pathfinding port,
  with a 600-query Java tie-break fixture.
- `Hy4-Flash` contributes the fastest observation layout (flat feature planes)
  and the strongest "regenerate goldens from Java in CI" discipline.

## Changes

1. **Pathfinding from GPT6Luna-OC**
   - Add `pathfinding.rs` with `PathFinder`, `BfsPathFinder`, and
     `AStarPathFinder`.
   - Preserve Java's neighbour order (up, right, down, left), Manhattan
     heuristic, open-list insertion rule, and first-step tie-breaking.
   - Add flat free-cell filling to `PhysicalGameState`/`GameState`, including
     pending move/produce reservations.
   - Port GPT6's 600-row Java A* fixture and parity test.
   - Expose a `pathfinding` benchmark mode.

2. **Flat observation fast path from Hy4-Flash**
   - Keep the existing Java-shaped `[feature][y][x]` observation API.
   - Add `get_vector_observation_flat` / partial equivalent as
     `[feature][y * width + x]`, which avoids the nested allocation pattern
     that made the base branch the slowest observation implementation.
   - Add parity tests against the existing nested API.

3. **Combat regression test for the Hy4-Flash crash**
   - Hy4 panics when a ready action kills a unit that also had a ready action in
     the same cycle (`engine.rs:592`). The base branch already matches Java, but
     has no regression test for this case.
   - Add a deterministic `melee14x12Mixed18.xml` scenario with a Java-derived
     final digest at 2,000 frames. This guards against the exact class of bug.

4. **CI from GPT6Luna-OC / Hy4-Flash**
   - Add a Rust workflow that runs formatting, Clippy, tests, and a release
     build. The base branch had no Rust CI.
   - Keep the existing Java differential scripts as the heavier manual gate.

5. **Reproducible common benchmark**
   - Commit the common Java/Rust harness used for the comparison, including
     step, no-op, map-load, clone, legal-action, observation, flat-observation,
     and pathfinding modes.
   - Add a report with the new branch's measured results against Java and the
     three original migration branches.

## Non-goals

- Do not port the whole Java AI/search ecosystem.
- Do not replace the existing JSON/XML formats.
- Do not change rule behavior to improve a benchmark.
- Do not remove the base branch's Java differential scripts or golden files.

## Acceptance gates

- `cargo test --release` passes.
- `cargo clippy --all-targets -- -D warnings` passes.
- `cargo fmt --check` passes.
- Common step digests match Java on at least 8x8, 16x16, barricades 24x24,
  melee 14x12, and BWDistantResources 32x32.
- Pathfinding matches the GPT6 Java fixture and stays within the same order of
  magnitude as the GPT6 path benchmark.
- The 2,000-frame melee regression matches the Java digest and does not panic.
- New branch is compared with the three original branches and Java using the
  committed common harness.

## Status

Implemented on `rust-migration/unified-core`:

- Pathfinding + 600-row Java A* parity fixture: `pathfinding.rs`,
  `tests/pathfinding.rs`, `tests/fixtures/java_astar_paths.csv`.
- Flat full/partial observations: `get_vector_observation_flat`, with parity
  tests against the Java-shaped nested API.
- Combat regression: `tests/combat_cycle_regression.rs` (2,000-frame
  `melee14x12Mixed18.xml`, matching the Java digest).
- Rust CI: `.github/workflows/rust-core.yml`.
- Common benchmark: `crates/microrts/src/bin/common_bench.rs`,
  `tools/java/CommonBench.java`, `scripts/common_bench.ps1`.
- Full differential: 1,260/1,260 state cases, 420/420 action cases, 108/108
  default state cases, 36/36 observation cases, 0 interop failures.
- Release test suite: 46/46 tests pass; fmt and Clippy clean.

Detailed numbers are in [`UNIFIED_PERFORMANCE.md`](../engine/UNIFIED_PERFORMANCE.md).
