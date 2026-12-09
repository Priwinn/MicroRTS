# microRTS Java → Rust Migration Plan

Status: active
Primary goals: **environment speed** and **behavioral equivalence with the Java master branch**.

This plan targets the microRTS simulation core, not the entire research codebase. The Java
`src/ai` tree contains 304 files (MCTS, minimax, AHTN, DSL synthesis, Weka models, etc.),
and `src/gui` is a Swing front end. Those are consumers of the environment, not the
environment itself. They can be ported later on top of the Rust core or continue to run
against it through an adapter.

The migration branch is `rust-migration/deepseekV41Flash-1017`. The plan and every phase
are committed separately so that equivalence and performance can be reviewed per step.

## 1. Scope

### In scope (the "core migration")

| Java master | Rust equivalent | Notes |
| --- | --- | --- |
| `rts.units.UnitType` | `units::UnitType` | All balance fields, `produces`/`producedBy` relationships |
| `rts.units.UnitTypeTable` | `units::UnitTypeTable` | Versions 1/2/3, conflict strategies, XML/JSON I/O |
| `rts.units.Unit` | `units::Unit` | Hit points, carried resources, owner, position, stable identity |
| `rts.Player` | `units::Player` | ID and resources |
| `rts.PhysicalGameState` | `pgs::PhysicalGameState` | Terrain, players, units, queries, cloning, XML/JSON I/O |
| `rts.UnitAction` | `action::UnitAction` | All six action types, ETA, execution, resource usage, vector encoding |
| `rts.ResourceUsage` | `action::ResourceUsage` | Position/resource conflicts |
| `rts.PlayerAction` | `action::PlayerAction` | Ordered unit/action assignment list, merge, validation |
| `rts.PlayerActionGenerator` | `action::PlayerActionGenerator` | Enumeration, random legal action, action index |
| `rts.UnitActionAssignment` | `state::UnitActionAssignment` | Unit identity, action, issue time |
| `rts.GameState` | `state::GameState` | `issue`, `issueSafe`, `cycle`, clone, integrity, next change time |
| `rts.PartiallyObservableGameState` | `state::PartiallyObservableGameState` | Per-player visibility filtering |
| `GameState.getVectorObservation` | `observation` module | Six fully-observable and eight partial-observability feature maps |
| `rts.Trace`, `rts.TraceEntry` | `trace` module | XML trace replay and writing; compressed terrain supported |
| Headless `rts.Game` loop | `game::Game` | Same issue → cycle ordering, max cycles, winner reporting |
| `ai.core.AI` | `ai::AI` trait | Minimal controller interface needed by the runner |
| `ai.RandomAI`, `ai.RandomBiasedAI` | `ai::RandomAI`, `ai::RandomBiasedAI` | Deterministic, seedable baseline controllers |
| XML/JSON serialization | `xml`, `json` modules | Wire-compatible with Java where the format is used |

### Out of scope for this migration

These remain in Java or are deliberately deferred; they do not affect the environment:

- `src/gui` (Swing), `MouseGame`, `RemoteGame`, socket/JNI transports.
- The 304 AI classes under `src/ai` except the two baseline random controllers.
- Weka-based learning, AHTN, SCV, DSL synthesis and tournament code.
- Zip-compressed traces (`Trace.toZip/fromZip`). XML traces are the canonical interchange
  for equivalence; zip support can be added later without touching the engine.
- Java reflection-based AI loading and the `config.properties` launcher. The Rust runner
  takes explicit arguments and can be wrapped by a CLI adapter later.

The core is considered complete when every in-scope item is implemented, tested against the
Java engine, and benchmarked.

## 2. Compatibility contract

Equivalence is defined at the observable simulation boundary, not at the source level:

1. Given the same map, unit type table, conflict policy, initial unit IDs, and the same
   sequence of `issueSafe` player actions, both engines produce the same:
   - unit list order, IDs, owners, positions, hit points and carried resources;
   - player resource totals;
   - assigned-action map contents, insertion order and issue times;
   - game time, winner and game-over status.
2. `getUnitActions` returns actions in exactly the Java order. This matters because
   `RandomBiasedAI` and many search AIs sample by index.
3. `getVectorObservation` returns the same `[feature][y][x]` values and orientation.
4. XML/JSON state, action, trace and UTT output is parsed by the Java master and vice versa.
5. With a fixed Java `java.util.Random` seed, non-deterministic damage and random move
   conflict resolution consume random numbers in the same order and produce the same result.

### Java quirks that must be preserved

Equivalence means preserving behavior, including historical bugs. The following are
intentional compatibility requirements:

- `Unit` equality is object identity, while `hashCode` is the public ID. Action assignments
  therefore key on a stable object identity, not on the mutable public ID. Rust uses an
  internal stable `slot` for this and keeps `id` separately.
- `Unit.next_ID` is a JVM-global counter. Loading a map advances it; producing a unit
  increments it even when the production is rejected for lack of resources.
- `UnitAction.ETA(TYPE_NONE)` returns `parameter` (which may be `-1`), and
  `TYPE_RETURN` uses `moveTime`, not `returnTime`.
- In `issue`, conflicting actions issued in the same cycle are replaced by
  `TYPE_NONE` actions whose duration is `min(duration_old, duration_new)`. The old
  assignment keeps its original issue time.
- `cycle` collects ready assignments before executing any of them. If an earlier action
  kills a unit, that unit's already-collected action still executes. Assignments that are
  removed from the map are still executed in that cycle.
- `PhysicalGameState.clone` shares the terrain array; Rust shares an `Arc` of terrain.
- `PhysicalGameState.compressTerrain` omits a final run of length one. The reader accepts
  both compressed and uncompressed strings. Keep the writer bug for byte compatibility.
- `UnitType.updateFromJSON` reads `harvestTime` from `"produceTime"`, defaults
  `sightRadius` to 10, ignores `"returnTime"`, and defaults `canMove`/`canAttack` to false.
  The XML path is the trustworthy one; the JSON behavior is matched for compatibility.
- `PartiallyObservableGameState.observable` is circular (squared Euclidean distance), and
  its vector observation adds visibility layers computed from currently retained units.
- Static randomness is process-global in Java. Rust provides explicit seed/reset hooks and
  uses the same 48-bit linear congruential generator as `java.util.Random`.

## 3. Target architecture

```
rust/
  Cargo.toml                 workspace + optimized release profile
  crates/microrts/
    src/
      lib.rs                 public API re-exports
      rng.rs                 JavaRandom-compatible LCG + seed hooks
      xml.rs                 minimal XML DOM for map/state/UTT/trace input
      json.rs                JSON reading/writing compatible with minimal-json output
      units.rs               UnitType, UnitTypeTable, Unit, Player
      pgs.rs                 PhysicalGameState and spatial queries
      action.rs              UnitAction, ResourceUsage, PlayerAction, generator
      state.rs               GameState, action assignments, conflict resolution
      observation.rs         vector observations and visibility
      trace.rs               Trace/TraceEntry XML replay and writing
      ai.rs                  AI trait, RandomAI, RandomBiasedAI, PassiveAI
      game.rs                headless match runner and settings
      bin/microrts.rs        CLI: run a match, replay/validate a trace
      bin/benchmark.rs       engine and match benchmarks
    tests/
      maps.rs                all 140 maps load and match Java metadata
      actions.rs             legal action lists and execution
      state.rs               conflict/cycle/clone/integrity tests
      observation.rs         fully/partially observable tensors
      trace.rs               XML trace round trips
  scripts/
    differential.ps1         Java vs Rust differential test driver
    benchmark.ps1            Java vs Rust benchmark driver
  tools/java/
    EquivalenceHarness.java  deterministic Java reference driver
    MatchBenchmark.java      Java match benchmark
    CoreGolden.java          emits golden snapshots for checked-in tests
```

### Data representation choices for speed

- `PhysicalGameState` stores units in a `Vec<Unit>` in Java list order. The list is small
  (typically < 100 units); linear scans are cache-friendly and preserve semantics. Cloning
  is therefore one allocation instead of a tree of objects.
- Terrain is `Arc<Vec<i32>>`; clones only bump a reference count. Mutation uses copy-on-write.
- `GameState` shares the immutable unit type table through `Arc<UnitTypeTable>`. Clones do
  not copy 6 unit types and their name strings.
- `clone_issue` shares the physical game state through `Arc<PhysicalGameState>` and copies
  only the ordered assignment list. A later cycle uses copy-on-write, which is safer than
  Java's accidental aliasing while keeping the common evaluate-only path cheap.
- The action-assignment map is an insertion-ordered `Vec<UnitActionAssignment>`. The Java
  `LinkedHashMap` ordering and replace-without-reordering semantics are preserved by a
  linear find; the vector is faster to clone and iterate for the small number of busy units.
- `UnitAction` is a compact value type (`i32` action type, parameter, x, y, optional unit
  type). The Java `r_cache` is an optimization only; Rust computes resource usage on demand
  because it is a handful of integer operations and avoids mutable-cache aliasing.
- Hot loops avoid `String`, `Box`, and per-unit allocation. Release builds use `opt-level=3`,
  `lto="fat"`, `codegen-units=1` and `panic="abort"` for benchmarks.

## 4. Phases

Each phase ends with a compiling crate, passing tests, and one commit.

### Phase 0 — Plan and baseline
**Deliverable:** this document; clean branch from `master`.
**Acceptance:** plan committed; branch named `rust-migration/deepseekV41Flash-1017`.

### Phase 1 — Data model, maps and unit type tables
**Deliverable:** Rust workspace, `units`, `pgs`, `xml`, `json`, map/UTT/state loaders.
**Acceptance:**
- All 140 maps under `maps/` load, including compressed terrain, and produce the same
  width, height, terrain, players and unit records as Java.
- UTT versions 1, 2 and 3 reproduce every balance field, including the quirks above.
- XML and JSON map/state round trips are readable by Java.
- Unit ID allocation matches Java after loading a map and creating units.

### Phase 2 — Actions and legal action generation
**Deliverable:** `UnitAction`, `ResourceUsage`, `PlayerAction`, `PlayerActionGenerator`.
**Acceptance:**
- `getUnitActions` order and contents match Java for every owned unit on every map.
- `ETA`, resource usage, equality and vector-action decoding match Java.
- `getPlayerActions`, `getPlayerActionsSingleUnit`, `getRandom` and `getActionIndex` match
  the Java enumeration order and size.
- Action execution matches Java for move, harvest, return, produce and attack, including
  random damage with a fixed seed.

### Phase 3 — Game state simulation
**Deliverable:** `GameState` with issue, issueSafe, cycle, force execution, clone,
cloneIssue, next change time, winner/game over and integrity checks.
**Acceptance:**
- Differential tests on small and large maps for all three conflict policies match Java
  state-for-state over thousands of cycles.
- Move conflicts, simultaneous kills, production-with-insufficient-resources and
  issue-after-kill behavior match exactly.
- Clone equality, clone-independence and assignment ordering match Java.

### Phase 4 — Observations
**Deliverable:** fully and partially observable vector observations.
**Acceptance:**
- All six fully observable feature maps and all eight partial feature maps match Java
  byte-for-byte for both players over differential games.
- Visibility circles, wall layer and feature-map orientation match.
- Observation benchmarks are reported.

### Phase 5 — Serialization, traces and headless runner
**Deliverable:** state/action/UTT XML+JSON, `Trace` XML read/write/replay, `AI` trait,
`RandomAI`, `RandomBiasedAI`, `PassiveAI`, `Game` headless runner and CLI.
**Acceptance:**
- Java can parse Rust-written states, UTTs and traces; Rust can parse Java-written files.
- Replaying a Java trace on Rust yields the same final state and winner.
- RandomAI/RandomBiasedAI matches Java with a fixed seed.
- A headless match can be run from the CLI with map, UTT version, conflict policy, seed,
  max cycles, and JSON/XML trace output.

### Phase 6 — Differential equivalence harness
**Deliverable:** Java reference driver and Rust comparison driver, scripts, checked-in
golden snapshots, and CI-friendly tests that skip gracefully if Java is unavailable.
**Acceptance:**
- The differential matrix covers: at least 12 representative maps (open, wall-heavy,
  chokepoints, high unit counts, no-resource), UTT versions 1/2/3, conflict policies 1/2/3,
  and at least 2,000 cycles per case.
- State snapshots (units, players, assignments, time, winner) match.
- Vector observation snapshots match.
- Failure output identifies the first diverging field.

### Phase 7 — Performance and final verification
**Deliverable:** benchmarks, profiling-driven optimizations, performance report.
**Acceptance:**
- Measure map load, `step`, `clone`, `getUnitActions`, `getVectorObservation`, and full
  matches on Java and Rust, with JVM warmup and release Rust builds.
- Rust must be faster than Java on all engine microbenchmarks and on full matches. The
  target is at least 3× on clone/step and at least 2× on full random matches; report the
  actual numbers rather than claiming the target.
- Final differential suite is green.
- `docs/migration/RUST_MIGRATION_STATUS.md` records what is complete, what is intentionally deferred
  and how to reproduce equivalence/benchmarks.

## 5. Equivalence test design

### Deterministic action policy

Both harnesses implement the same policy so that action generation itself is tested:

```
for time in 0..max_cycles:
    for player in [0, 1]:
        pa = empty
        for unit in pgs.units (list order):
            if unit.player == player and no current assignment:
                actions = unit.getUnitActions(gs)
                idx = splitmix64(seed ^ time ^ (player << 32) ^ unit.id) % actions.len()
                pa.add(unit, actions[idx])
        gs.issueSafe(pa)
    gs.cycle()
```

The policy is deliberately simple but exercises every generated action. It does not rely on
either engine's RNG, so any divergence is an engine bug. For random-damage runs, both sides
seed the engine RNG and the policy stays deterministic.

### Snapshot comparison

The Java driver prints canonical JSON lines for selected cycles (for example every 100
cycles and the final cycle) containing:

- `time`, player resources, winner;
- units in list order: `id`, `player`, `type`, `x`, `y`, `resources`, `hitpoints`;
- assignments in insertion order: `unit slot/id`, `issue time`, action fields;
- optionally, the six/eight observation layers.

Rust prints the same format. A line-by-line diff pinpoints the first divergence. Full state
JSON is also compared at the end.

### Golden tests

A small set of Java-generated snapshots is checked into `rust/crates/microrts/tests/golden/`
so that CI can verify equivalence without a JDK. The differential script regenerates them
on demand.

### RNG parity

`rng::JavaRandom` implements the exact `java.util.Random` algorithm: 48-bit seed, multiplier
`0x5DEECE66D`, addend `0xB`, power-of-two and rejection `nextInt` paths. Tests compare
sequences against values generated by Java.

## 6. Performance plan and metrics

Initial baselines to collect before optimization:

- JVM: `-Xms2g -Xmx2g -XX:+UseParallelGC`, 2,000 warmup cycles, then timed.
- Rust: `cargo build --release`, same workload, several repetitions, report median.

Workloads:

1. Load every map 100 times.
2. Clone a mid-game `GameState` 100,000 times.
3. `getUnitActions` for all owned units, 100,000 iterations.
4. `getVectorObservation` for both players, 10,000 iterations.
5. Full headless random-policy matches on `basesWorkers8x8`, `BWDistantResources32x32`,
   `GardenOfWar64x64`, 500 matches each.
6. `issueSafe + cycle` throughput on a busy state.

Optimization order, driven by measurements:

1. Remove cloning of UTT and terrain (Arc).
2. Keep assignments in a contiguous ordered vector.
3. Avoid strings in action generation and state stepping.
4. Avoid allocation in `issueSafe` validation and observations.
5. Profile and tune the remaining hot path; do not micro-optimize before measuring.

## 7. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Preserving Java bugs | Explicit quirk list; tests pin each behavior |
| Map XML dialect variations | Load all 140 maps in tests; support compressed/uncompressed terrain |
| `next_ID` static state | Atomic process-global counter plus reset hook; harness resets per case |
| Unit identity vs ID | Stable internal slots; IDs remain mutable and serialized |
| LinkedHashMap ordering | Ordered vector + replace-in-place semantics + tests |
| Static RNG divergence | JavaRandom clone and seed hooks |
| Clone aliasing differences | Document cloneIssue copy-on-write as an intentional safety improvement; test all observable evaluate-only paths |
| Huge AI tree | Scope frozen; AI trait and random baselines only |
| Benchmark noise | Warmups, medians, fixed release profile, report environment |

## 8. Definition of done

- `cargo test --release` passes in `rust/`.
- The differential harness passes for the full matrix.
- All in-scope files/classes have Rust counterparts or documented equivalents.
- A Java trace can be replayed by Rust with identical outcome.
- Rust-written traces/states are readable by the Java master.
- Performance report shows Rust faster on step/clone/match workloads.
- `docs/migration/RUST_MIGRATION_STATUS.md` contains the final status and reproduction commands.

## 9. Execution log

| Phase | Commit | Status |
| --- | --- | --- |
| 0 — Plan | `4167768` | complete |
| 1 — Data model, maps, UTT | `4f03ec2` | complete; all 140 maps load |
| 2 — Actions and generation | `8c97dfd` | complete; 420/420 action-diff cases |
| 3 — GameState simulation | `e5a81ce` | complete; conflict/cycle/clone tested |
| 4 — Observations | `175ed48` | complete; full/partial tensors match |
| 5 — Serialization, traces, runner | `cb1d8d9` | complete; Java↔Rust trace replay verified |
| 6 — Differential harness | `d8badde` | complete; full 1,260-case matrix green |
| 7 — Performance and final verification | `10f56ac` | complete; benchmarks and verification recorded |
