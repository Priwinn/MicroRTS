# Java to Rust Core Migration Plan

## Goals

1. **Increase environment throughput.** Make the headless simulation and pathfinding faster for AI training and evaluation. Compare release Rust builds with the Java engine on the same fixtures and workload; the initial target is at least **2x the Java simulation throughput** without weakening equivalence checks. Publish measurements rather than treating the target as an assumed result.
2. **Preserve behavior.** The current Java engine on `master` is the reference for deterministic matches. Preserve tick timing, map coordinates, action ordering, resource reservation, conflict handling, unit IDs within a match, and pathfinding tie-breaking. Use golden states/actions and replay tests to catch drift.
3. **Keep the port incremental and auditable.** Build a standalone Rust core beside the Java source. Keep Java available as a reference and for unported integrations until a separate cutover is approved.

## Reference and scope

- Reference snapshot: `master` at `72f2fd9` (`Update README.md`).
- The first migration target is the **headless rules/runtime core**: physical maps and units, players and unit types, action/resource models, turn scheduling and execution, legal action generation, observations/partial observability, and BFS/A* pathfinding.
- Preserve the existing XML map format and the established JSON state/action representation needed for experiment tooling. Supply a Rust library API and a small headless CLI so the migrated environment can be exercised without Swing or Java.
- Keep the Swing GUI, the large set of Java AIs/search algorithms, synthesis/DSL packages, tournament UI, and JNI/socket integrations out of the core port. They are clients of the engine, not rules/runtime; they can be migrated or adapted after the core is stable. Java remains unchanged during this work and is the behavioral oracle.
- This is a semantic/API migration, not a byte-for-byte Java API port. Rust uses explicit ownership and errors, but external map/state behavior and deterministic rules must match.

## Compatibility contract

- Terrain and cells are row-major (`x + y * width`); directions are up, right, down, left, with up decreasing `y`.
- Preserve Java's unit/list iteration order where it affects produced units, action ordering, simultaneous action conflicts, or path ties.
- Preserve action durations and completion timing; `cycle` advances one frame and executes actions whose start time plus ETA is reached.
- Preserve destination/resource conflict checks and the configured cancel-both, cancel-random, and cancel-alternating policies. Deterministic version-1 games and cancel-both are the primary exact-parity gate. Any stochastic compatibility path must accept an explicit seed and be tested separately.
- Preserve the existing 4-connected movement rules, attack ranges, harvest/return behavior, production costs, and victory conditions.
- Keep default rules/data compatible with the Java `UnitTypeTable`; explicitly document and test any legacy Java behavior that is intentionally corrected.

## Phases and commit boundaries

Each phase is a separate commit. A phase is complete only when its acceptance checks pass.

### Phase 0 — Plan and baseline (this commit)

- Record the scope, observable contracts, phase gates, and performance methodology.
- Confirm the clean branch starts from the specified `master` revision.
- Acceptance: this plan is committed on `rust-migration/GPT6Luna-OC`; no other branch is used as input.

### Phase 1 — Rust crate, data model, and map compatibility

- Add a dependency-light `rust/` crate with typed unit/player IDs and validated map dimensions/terrain.
- Port players, unit types/default tables, units, and physical game state.
- Load the repository's XML maps (including compressed terrain) and implement core map queries, cloning/snapshots, unit lookup, and winner detection.
- Acceptance: Rust tests load every checked-in `maps/**/*.xml`; fixture tests verify row-major terrain, unit order/IDs, players, and default unit-table values.

### Phase 2 — Rules and deterministic simulation

- Port `ResourceUsage`, unit/player actions, legal action checks, action issue/conflict resolution, state cloning, completion checks, and frame stepping.
- Implement movement, harvesting, return-to-stockpile, production, attacks, damage, death/removal, and win conditions.
- Acceptance: rule-by-rule tests plus a deterministic Java-authored replay fixture produce the same state after each event/frame; `cargo test` passes.

### Phase 3 — Environment-facing core APIs

- Port legal action generation/resource-aware combinations, game observations and partial observability, and BFS/A* pathfinding.
- Preserve Java action order and path tie-breaks; add state/action JSON interoperability and a headless simulate/replay entry point.
- Acceptance: map/action/observation fixtures match Java; deterministic path-query fixtures match reference distances and first actions; malformed inputs return errors rather than panic.

### Phase 4 — Hot-path optimization and cutover readiness

- Measure release-mode ticks/s, path queries/s, and action-generation throughput against the Java reference on identical 8x8 and 32x32 fixtures. Warm up both runtimes and report medians across repeated runs.
- Profile before optimizing; focus on hot-path allocation, occupancy/free-cell lookup, action scheduling, and pathfinding scratch storage. Keep optimized and simple reference behavior covered by the same parity tests.
- Add documented build/run/benchmark commands and CI checks for formatting, tests, and release build.
- Acceptance: full core parity suite passes, all maps load, benchmark results are recorded, and speed claims reflect measured data. Do not remove the Java reference or claim migration of the GUI/AI ecosystem in this phase.

## Performance and equivalence gates

- The benchmark must use the same maps, rules version, action sequence, build mode/warmup policy, and number of simulated frames in both runtimes. Report at least median and range, along with machine/runtime details.
- Track simulation throughput and pathfinding separately so a fast parser or CLI cannot mask a slow environment loop.
- Exact state parity is required for deterministic version-1 fixtures: frame number, player resources, unit IDs/order/types/positions/HP/carrying, active action/timing, terrain, and winner. Compare action lists and first path steps where the Java implementation defines stable ordering.
- Performance is an optimization goal, never a reason to change game rules. If the initial 2x target is not met, report the measured gap and remaining bottleneck instead of weakening the parity gate.

## Rollback and migration policy

- Keep Java source and tests intact as a reference during the Rust core port. The Rust crate is independently buildable and can be evaluated without changing current Java users' entry points.
- A later application cutover should be a separate decision after consumers (AI API, GUI, replay tooling, sockets/JNI) have migration plans and the core has passed parity/performance gates.

## Phase 4 measurements

The representative application benchmark uses `issueSafe`, as `rts.Game` does. On an Intel Core i7-12700K running Windows 10.0.26200 with Rust 1.100.1 release and OpenJDK 21.0.6, seven-sample medians after warmup were:

| Workload | Map | Java median (range) | Rust median (range) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `issueSafe` simulation | 8x8 bases/workers, 6 units | 1.88M (1.18–1.94M) ticks/s | 4.53M (4.48–4.57M) ticks/s | 2.41x |
| `issueSafe` simulation | 32x32 chambers, 18 units | 1.25M (0.91–1.30M) ticks/s | 4.41M (4.36–4.47M) ticks/s | 3.53x |
| A* pathfinding | 8x8 bases/workers | 1.23M (0.77–1.28M) queries/s | 5.42M (5.04–5.56M) queries/s | 4.41x |
| A* pathfinding | 32x32 chambers | 0.17M (0.13–0.18M) queries/s | 0.42M (0.42–0.44M) queries/s | 2.43x |

The direct-`issue` diagnostic is approximately 0.93x Java on 8x8 and 1.19x on 32x32; it is not the application loop used for the 2x acceptance target. Full measurement commands and raw benchmark runners are documented in `rust/README.md` and retained in `rust/reference/`.
