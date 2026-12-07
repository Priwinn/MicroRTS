# MicroRTS: Java to Rust Migration Plan

**Status:** proposal
**Primary goals:** environment speed and behavioral equivalence
**Reference snapshot:** `72f2fd9` (current `master`, 2026-12-07)
**License:** GPLv3 (see [Licensing](#12-licensing-and-distribution))

> **Implementation status (2026-12):** the headless core and format layer are
> ported in `rust/`, and the semantic gate is green: 140/140 maps, 280/280
> traces with exact snapshots, Java differential fixtures for action
> generation, observations/masks, rewards, conflict policies, RNG and JSON
> UTTs, plus deterministic cross-play digests. See `docs/equivalence.md` for
> the evidence and `docs/benchmarks.md` for measured Java-vs-Rust numbers.
> Bindings (`microrts-ffi`, `microrts-py`) and ported AI policies remain out
> of scope for the core migration.

---

## 1. Executive summary

Port the **headless simulation core**, not the whole repository.

The engine (`src/rts` + `src/rts/units`, about **5.7k lines of Java**) is small, deterministic, integer-only, and has no I/O in its hot loop. The other **~42.5k lines of AI code**, the Swing GUI, the synthesis/AHTN/Weka experiments, and the tournament runner should stay in Java behind a process boundary until there is a concrete reason to port them.

Recommended shape:

- A Rust workspace with a `microrts-core` crate (pure simulation), `microrts-io` (map/trace/UTT formats), `microrts-ffi` (C ABI), `microrts-py` (PyO3/NumPy), and `microrts-cli` (replay verifier and benchmarks).
- **Equivalence first, speed second.** Freeze the current Java behavior as the contract. Do not "clean up" semantics while porting; fix them only behind explicit, versioned compatibility flags.
- Use the existing **280 trace files (4.4 MB) and 140 maps** as the first conformance corpus, then generate a larger differential corpus from a Java reference harness.
- Recreate the exact Java `LinkedHashMap` ordering, unit-ID allocation, conflict resolution, RNG, action ordering, and observation encodings. These are the real migration cost, not the 5.7k lines.
- Expose a Python environment that matches the shapes and step semantics of `JNIGridnetClient` so MicroRTS-Py can switch backends. Keep a Java bot bridge for the unported AI zoo.

Expected effort for one experienced Rust engineer: **11-14 weeks** to a release candidate; **6-8 weeks** with two engineers splitting core semantics and bindings/verification. Performance targets are set after a Phase 0 baseline, but a 5-10x step throughput improvement is a reasonable expectation on 16x16+ maps because of algorithmic fixes (occupancy grid) and the removal of GC.

---

## 2. Scope

### 2.1 In scope

| Area | Files | Java LOC | Port? | Notes |
|---|---:|---:|---|---|
| `src/rts` incl. `rts/units` (`GameState`, `PhysicalGameState`, `UnitAction`, `PlayerAction`, `Unit`, `UnitTypeTable`, ... ) | 19 | 5,674 | **Yes** | The environment contract |
| `src/util` (`XMLWriter`, `Pair`, ...) | 5 | 492 | Replace | Only writer/helper behavior is needed |
| `src/ai/reward` | 9 | 360 | **Yes** | Part of the RL environment API |
| `src/ai/evaluation` | 8 | 417 | **Mostly** | Needed by reward functions and baseline bots |
| `src/ai/jni` | 4 | 154 | Replace | PyO3 + a compatibility shim |
| `src/ai/core` | 6 | 547 | Mirror | As a small `Policy` trait |
| `src/tests` + `test/` | 32 | 4,298 | Port harness only | Verification, not the experiment zoo |
| `src/tournaments` | 4 | 589 | Optional | Could be a CLI later |
| `src/gui` | 14 | 3,284 | **No** | Keep Java viewer or build a separate trace viewer |
| `src/ai` (everything else) | ~258 | ~41k | **No** | Java bridge; port only specific bots if needed |

### 2.2 Explicit non-goals (v1)

- Porting the 285-file AI zoo (MCTS, minimax, AHTN, synthesis, Puppet, portfolio, Weka, SCV, ...).
- Porting Swing (`gui`).
- Reimplementing `ai.socket` and tournament infrastructure. The existing Java socket protocol can be reused as a bridge.
- Bit-identical Java floating-point AI behavior. The engine is integer-only; evaluation functions are optional.

### 2.3 Definition of "environment"

For this plan, "environment" means:

1. Simulation: `PhysicalGameState`, `GameState`, `Unit`, `UnitAction`, `PlayerAction`, `PlayerActionGenerator`, conflict policies, partial observability.
2. Formats: XML maps, zipped XML traces, JSON state/trace/UTT, compressed terrain.
3. Observations and action masks used by learning code (`getVectorObservation`, `getValidActionArray`, `fromVectorAction`).
4. Episode loop semantics: reset, step, rewards/dones, max cycles, winner.

---

## 3. Why this boundary

The core is a good fit for Rust:

- **Small and self-contained:** 19 files / 5,674 LOC; dependencies in the hot path are only `jdom`/`minimal-json` at the edges.
- **Integer-only simulation:** no floating point in transitions, which makes exact equivalence tractable.
- **No concurrency in the Java simulation:** one `GameState` is mutated by one thread; Rust can expose `Send` environments and batch them with `rayon`.
- **Allocation-heavy hot paths:** `getUnitAt` is a linear scan, `free` allocates 2D arrays, action generation uses `LinkedList`, and every MCTS node clones the full state. These are direct optimization opportunities.
- **Existing oracle:** the trace corpus plus the Java implementation itself give us a practical differential-testing setup.
- **Deprecation:** upstream is no longer maintained (README, Aug 2025), so the target is a frozen snapshot, not a moving spec.

The AI zoo is where the complexity is, and it is mostly research code with reflection, CLI coupling, Swing dependencies, and third-party jars. Porting it would dwarf the engine and would not improve environment speed.

---

## 4. Target architecture

### 4.1 Workspace layout

```text
rust/
  Cargo.toml                    # workspace
  crates/
    microrts-core/              # pure simulation, no I/O, no unsafe
      src/
        lib.rs
        unit_type.rs
        unit.rs
        player.rs
        pgs.rs                  # PhysicalGameState
        state.rs                # GameState
        action.rs               # UnitAction, ActionKind
        player_action.rs
        action_generator.rs
        resource_usage.rs
        observation.rs          # full + partial observability
        rng.rs                  # java.util.Random-compatible
        error.rs
    microrts-io/                # XML/JSON/zip formats
      src/
        map_xml.rs
        trace_xml.rs
        utt_json.rs
        state_json.rs
        compat.rs               # legacy quirks / flags
    microrts-ffi/               # C ABI (cdylib) for non-Python hosts
    microrts-py/                # PyO3 + numpy bindings
    microrts-cli/               # replay verifier, headless runner, bench
  corpus/                       # golden traces, generated scenarios, manifests
  tools/reference/              # Java harnesses used to generate/compare
```

The core crate must not depend on `serde`, `zip`, `quick-xml`, or `pyo3`. This keeps the hot path fast and makes the semantic layer easy to test in isolation.

### 4.2 Core data model (recommended)

```rust
pub struct UnitId(pub u64);
pub struct UnitTypeId(pub u16);

pub struct UnitTypeTable {
    types: Vec<UnitType>,
    move_conflict_resolution_strategy: ConflictPolicy,
}

pub struct Unit {
    pub id: UnitId,
    pub type_id: UnitTypeId,
    pub player: i8,          // -1 = neutral, matching Java
    pub x: i32,
    pub y: i32,
    pub resources: i32,
    pub hitpoints: i32,
}

pub struct PhysicalGameState {
    width: i32,
    height: i32,
    terrain: Arc<Terrain>,             // shared across clones, like Java
    players: Vec<Player>,
    units: Vec<Unit>,                  // insertion order matters
    unit_index: HashMap<UnitId, usize>,
    occupancy: Vec<Option<UnitId>>,    // width * height, x + y * width
}

pub struct GameState {
    pub time: i32,
    pub pgs: PhysicalGameState,
    pub utt: Arc<UnitTypeTable>,
    unit_actions: IndexMap<UnitId, UnitActionAssignment>, // LinkedHashMap order
    unit_cancelation_counter: u32,
    rng: JavaRandom,                   // only used by non-deterministic policies
}
```

Key choices:

- **IDs instead of object references.** Java compares `Unit` objects by identity in places and by ID in others; an explicit `UnitId` makes the intended identity clear and avoids `Rc<RefCell<Unit>>` in the hot path.
- **`IndexMap` for `unit_actions`.** The Java field is declared `HashMap` but initialized as `LinkedHashMap` (`GameState.java:42`). Iteration order affects conflict resolution, action execution, and serialization. `IndexMap` gives insertion order with O(1) lookup; overwriting an existing key preserves its position, and remove/reinsert moves it to the end, matching `LinkedHashMap`.
- **`Vec<Unit>` plus an occupancy grid.** Preserve unit insertion/removal order. `getUnitAt(x, y)` becomes O(1) instead of O(n). Every mutation path (`move`, `produce`, kill, harvest depletion, map load) must update the grid; keep a debug-only linear-scan check to catch desync.
- **`Arc<Terrain>`** mirrors Java's shared terrain on clone. Mutating terrain requires `Arc::make_mut` (copy-on-write), unlike Java's `setTerrain(x, y, v)`, which mutates the shared array. This is a safe, documented divergence; map editing is not an environment hot path.
- **No hidden global state.** `Unit.next_ID` in Java is a JVM-global static. Rust uses a per-`World`/`GameState` allocator seeded from the maximum ID in the loaded map. A `legacy_global_ids` feature can emulate the JVM behavior for exact trace reproduction if required.
- **`#![forbid(unsafe_code)]`** in `microrts-core`; FFI and Python crates are the only places with `unsafe`.

### 4.3 Action representation

```rust
pub enum Direction { Up, Right, Down, Left }

pub enum ActionKind {
    None { duration: i32 },
    Move { direction: Direction },
    Harvest { direction: Direction },
    Return { direction: Direction },
    Produce { direction: Direction, unit_type: UnitTypeId },
    AttackLocation { x: i32, y: i32 },
}

pub struct UnitAction {
    pub kind: ActionKind,
    // Optional, behind a compatibility feature:
    // cached_resource_usage: OnceCell<ResourceUsage>,
}
```

This replaces Java's `type` + `parameter` + `x` + `y` + `unitType` fields while preserving the observable semantics. The I/O layer canonicalizes exactly what Java serializers write. Do **not** expose a general `parameter` field to the simulation; map it at the format boundary.

`PlayerAction`:

```rust
pub struct PlayerAction {
    pub actions: SmallVec<[(UnitId, UnitAction); 16]>,
    pub resource_usage: ResourceUsage,
}
```

Java allows duplicate actions for the same unit and actions for null units in some paths; the safe API should reject them, while a `legacy` mode can preserve the behavior for trace replay.

`ResourceUsage`:

```rust
pub struct ResourceUsage {
    positions_used: SmallVec<[u32; 2]>, // action uses at most one tile
    resources_used: [i32; 2],           // Java hardcodes two players
}
```

Keep duplicates in `positions_used` and keep the odd `consistentWith` condition (see the trap list). Do not replace it with a set until the corpus proves it does not change outcomes.

### 4.4 Engine API sketch

```rust
impl GameState {
    pub fn new(pgs: PhysicalGameState, utt: Arc<UnitTypeTable>) -> Self;

    pub fn issue(&mut self, pa: &PlayerAction) -> bool;
    pub fn issue_safe(&mut self, pa: &mut PlayerAction) -> Result<bool, SafeIssueError>;

    pub fn cycle(&mut self) -> bool;             // true if game over
    pub fn force_execute_all_actions(&mut self);
    pub fn next_change_time(&self) -> i32;

    pub fn unit_action(&self, u: UnitId) -> Option<&UnitAction>;
    pub fn action_assignment(&self, u: UnitId) -> Option<&UnitActionAssignment>;
    pub fn is_complete(&self) -> bool;

    pub fn clone_state(&self) -> GameState;
    pub fn clone_issue(&self, pa: &PlayerAction) -> GameState;

    pub fn units_actions(&self, u: UnitId, none_duration: i32) -> SmallVec<[UnitAction; 16]>;
    pub fn player_actions(&self, player: i8) -> PlayerActionGenerator;

    pub fn vector_observation(&self, player: usize, out: &mut ObservationBuffer);
    pub fn legal_action_mask(&self, player: usize, max_attack_range: usize, out: &mut [u8]);
}
```

Use `i32` for time/coordinates until profiling shows a reason to shrink. Java's arithmetic is `int`; using unsigned types can silently change edge behavior (negative directions, `-1` neutral player, out-of-bounds checks).

### 4.5 Error handling

- Parsing and I/O return `Result<T, Error>`; never panic on malformed maps/traces.
- Simulation integrity checks return typed errors. `issue_safe` has `Permissive` (Java behavior: replace illegal actions with `NONE`) and `Strict` (return an error) modes.
- Java calls `System.exit(1)` on a null unit in `issueSafe`; do not reproduce process exit. Return `SafeIssueError::NullUnit` in strict mode and log/skip in permissive mode. Document this divergence.
- `debug_assert!` for internal invariants (occupancy/index consistency, action timestamps, unit IDs).

---

## 5. The equivalence contract

Define equivalence before writing code. "Same behavior" means:

| Level | Contract |
|---|---|
| **E0: Parse** | All 140 maps and 280 traces load with the same unit/type/player/terrain data as Java. |
| **E1: Replay** | Replaying each trace entry reproduces the trace's `PhysicalGameState` (units, positions, HP, carried resources, player resources), the result of `issueSafe`, and the final winner. |
| **E2: Transition** | Given the same initial state, action stream, UTT, conflict policy, and RNG seed, `issue`/`issueSafe`/`cycle` produce identical state, action assignments, and return values over millions of differential steps. |
| **E3: Observation/actions** | `getVectorObservation` (full and partial), legal-action masks, action ordering, and action-vector conversion are identical. |
| **E4: Episode** | The episode loop (reset, per-cycle issue/cycle, max cycles, rewards/dones, winner) matches the Java RL client for scripted policies. |
| **E5: Format** | XML/JSON output is semantically identical; byte-identical where a client depends on exact formatting (golden files, Java bridge). |

For deterministic modes (default UTT and `CANCEL_BOTH`), E2 means exact integer behavior. For non-deterministic modes, exactness is conditional on the same `java.util.Random` seed and call sequence; otherwise only distributional equivalence is claimed. For partial observability, E3 covers the observer-specific filtering.

### 5.1 Known semantic traps (must be characterized and tested)

These are not minor details; each one has caused or can cause divergent games.

| # | Java behavior | Why it matters | Rust decision |
|---:|---|---|---|
| 1 | `unitActions` is a `LinkedHashMap` (despite the `HashMap` declaration). | Iteration order drives conflict checks, action execution order, and serialization. | `IndexMap<UnitId, UnitActionAssignment>`; never use `HashMap` iteration in the engine. |
| 2 | `Unit.next_ID` is a JVM-global static; map loading bumps it to `max(ID)+1`; IDs persist across episodes in one JVM. | Trace/map IDs and generated-unit IDs must match; per-env isolation is better for RL but changes IDs. | Per-environment `IdAllocator`; `legacy_global_ids` feature for exact JVM emulation. |
| 3 | `GameState.issue` cancels conflicting actions: same-cycle conflicts use `min(ETA_old, ETA_new)` and the conflict policy (cancel both/random/alternating); late conflicts replace only the new action with `NONE`. The new action's `ResourceUsage` is computed **before** cancellation and is not recomputed. | Move/produce conflicts determine the entire game. | Port line by line, including iteration order and the stale `ru`. Test all three policies. |
| 4 | `cycle` snapshots all due assignments, then removes/executes them. A unit killed earlier in the same snapshot can still execute its action later. | Attack/move ordering and deaths differ if actions are skipped. | Execute the snapshot in order; do not skip units that were removed from the live state. |
| 5 | `ResourceUsage.consistentWith` has an extra `sum > 0` guard and hardcodes two players. | Legality and resource spending differ on corner cases. | Exact port with `[i32; 2]`; keep duplicate positions. |
| 6 | `UnitAction.resourceUsage` caches on the first call (`r_cache`); the copy constructor drops the cache, but `PlayerAction.clone` shares the action object. | Reused action objects can carry stale tile reservations. | Default: pure function (no cache), validated by the corpus. If a divergence appears, enable a `legacy_resource_cache` feature that matches the sharing rules. |
| 7 | `Unit.getUnitActions` order is: attacks (range 1: up/right/down/left; range > 1: unit-list order), harvests, returns, produce actions (per produced type, up/right/down/left), moves, then `NONE`. | `PlayerActionGenerator` enumeration, random sampling, and masks all depend on order. | Exact order; unit tests compare the full vector, not just the set. |
| 8 | `UnitAction.equals` is type-specific: `MOVE`/`HARVEST`/`RETURN`/`NONE` compare only `parameter`; `ATTACK_LOCATION` compares `x,y`; `PRODUCE` compares `parameter` and `unitType` reference identity. `UnitType.equals` compares names, but the action uses `==`. | `canExecuteAction` and generator indexing use `equals`/`contains`. | Enum equality with `UnitTypeId`; do not derive a single structural equality that includes irrelevant fields. |
| 9 | `PhysicalGameState.getAllFree` allocates `[width][height]` but indexes `[x][y]`; `getUnitsAround` treats `width`/`height` as half-extents (`<=`). | Non-square maps and API callers see surprising orientation/ranges. | Replicate exactly behind `legacy_grid_orientation` or expose `FreeGrid::get(x,y)`; do not silently change. |
| 10 | `compressTerrain` drops a final run of length 1 (the post-loop append is guarded by `occurrences > 1`). | JSON/XML round-trip can lose a trailing cell. | Replicate byte-for-byte in `compat` mode; expose a corrected `strict` writer. Default Java writers use uncompressed terrain, so this is mostly an edge case. |
| 11 | `getUnitAt` is O(n); `free` scans all units and all action reservations; `getUnitActions` scans all units for four neighbors. | Dominant cost on larger maps and in MCTS. | Occupancy grid; reservation bitset; keep a debug linear-scan oracle to prove equality. |
| 12 | `PartiallyObservableGameState` shares unit objects and assignment objects with the full state (`cloneKeepingUnits` + `putAll`), then filters enemies by sight radius. | Object sharing can accidentally mutate the full state; observation layers 6-8 depend on the exact filtering. | Implement as a filtered view/clone with explicit ownership; compare tensors. Do not share mutable units across states. |
| 13 | `Game` issues both players' actions every cycle, then calls `cycle`; `issueSafe` mutates the passed `PlayerAction` (substitutions/cancellations). | Episode behavior and AI reuse. | `issue_safe(&mut PlayerAction)`; runner mirrors reset/pre-game/episode order. |
| 14 | `GameState.r` and `UnitAction.r` are static `java.util.Random`; `CANCEL_RANDOM` and v3 damage consume them. | Non-deterministic modes are not reproducible without seed control. | `JavaRandom` with explicit seed; test-only Java seed hooks; per-env RNG. |
| 15 | `UnitType.updateFromJSON` reads `harvestTime` from `"produceTime"`, sets `produceTime` twice, never reads `returnTime`, and defaults `harvestAmount`/`sightRadius` to 10. | A JSON UTT does not load the fields it appears to load. | Replicate in `legacy_json_utt` mode; add a corrected mode with a format version. This must be tested against `utts/TestUnitTypeTable.json`. |
| 16 | `winner()`/`gameover()` count owned units only; neutral units are ignored. `equivalents()` ignores unit IDs and carried resources. | Win conditions and equality checks. | Exact port; separate `state_digest()` for testing that includes IDs/resources. |
| 17 | `cloneChangingUTT` only updates HP when the unit is at full HP (`hp == old_type.hp`). | UTT-switching experiments. | Exact port; test with damaged units. |
| 18 | `PlayerAction.integrityCheck` only checks that all actions belong to one player; it does not check duplicate units. | `issueSafe` accepts some odd inputs. | Preserve in permissive mode; add stricter validation as an option. |
| 19 | `PlayerActionGenerator.getActionIndex` uses mixed-radix indexing with the generator's choice order. | Reproducing action indices for MCTS/RL. | Exact port; test against Java on randomized actions. |
| 20 | XML writers use class names as tags and specific attribute order/spacing (`TraceEntry` writes `time = "..."` with spaces). | Byte-level trace compatibility and external tooling. | Match Java output in the I/O crate; canonical hash independent of whitespace. |
| 21 | `JNIAI.getAction` calls `PlayerAction.fromVectorAction(...)` and then `fillWithNones(gs, player, 1)`: unselected idle units receive a **1-cycle** `NONE`, not the usual 10-cycle one. | RL step semantics and unit availability differ if omitted. | The Python/RL env must apply `fillWithNones(..., 1)` after vector-action conversion; test against `JNIGridnetClient` fixtures. |

**Rule:** every trap above gets a named regression test and, where relevant, a Java fixture. The port is not "done" until all are covered.

### 5.2 Porting method (per Java file)

1. Keep the Java file open next to the Rust module; port the public surface first, then the body.
2. Write a fixture test for each method with non-obvious semantics (`issue`, `issueSafe`, `cycle`, `getUnitActions`, `getVectorObservation`, `getActionIndex`).
3. Port the body as literally as Rust allows. Do not rename concepts, reorder checks, deduplicate actions, or "simplify" conditions during the first pass.
4. Add the behavior to the trace replay/differential corpus immediately; a method is not ported until the corpus exercises it.
5. Optimize only after the corpus passes, and keep the optimized path behind tests that compare against a slow reference implementation.

This is slower for the first 2 weeks than a free-form rewrite, and much faster for the remaining 10.

---

## 6. Verification program

This is the most important part of the plan. The Rust engine is only useful if it can be trusted.

### 6.1 Phase A: Golden corpus from the existing repository

- Load and parse all **140 maps** and **280 traces**.
- Replay every trace with `microrts-cli verify`:
  - Cycle to each `TraceEntry.time`.
  - Compare the simulated `PhysicalGameState` with the trace snapshot: unit count and per-unit `(ID, type, player, x, y, HP, resources)`, using the same position/type ID-sync heuristic as Java where historical traces have ID drift; compare player resources and, where IDs align, unit order.
  - Apply the trace actions through `issueSafe`; compare the boolean result.
  - Continue to the next entry; compare the final winner.
- Use the trace's embedded UTT for both the state and the actions. `TestTracesIntegrity` loads the map with a fresh default UTT, which can make produce actions reference different `UnitType` objects; do not copy that inconsistency into the Rust oracle. Prefer `Trace.getGameStateAtCycle` with the trace UTT, or add a harness that uses one UTT consistently.
- Java's `TestTracesIntegrity` only checks legality, so it is a starting point, not sufficient. The Rust test must also compare the snapshots.

Existing traces are mostly UTT v1 and default policy. They do not cover v2/v3, random/alternating conflicts, or partial observability. That is why Phase B exists.

### 6.2 Phase B: Java reference harness and differential corpus

Add a small Java tool under `tools/reference/` (not part of the Rust port):

1. **Canonical state dump.** Serialize a state to a deterministic text/JSON form:
   - time, UTT fingerprint (canonical UTT JSON hash), conflict policy;
   - players `(ID, resources)` in order;
   - units in `pgs.units` order: `(ID, type name, player, x, y, HP, resources)`;
   - assignments in `unitActions` order: `(unit ID, assignment time, action type/parameters)`;
   - cancellation counter and RNG seed/state (for non-deterministic modes).
   Hash with SHA-256 (available in both JDK and Rust).
2. **Scenario replayer.** Read an NDJSON scenario (map or inline state, UTT version, policy, PO observer, seed, per-step actions and operation `issue`/`issueSafe`/`cycle`), apply it, and emit pre/post hashes plus full post-state on mismatch.
3. **Seed hooks.** For non-deterministic tests, set `UnitAction.r` and `GameState.r` (public statics) from a seed; use reflection for `PlayerActionGenerator.r` if needed. Add a test-only setter rather than changing simulation code.
4. **Corpus generator.** Cover:
   - maps: 8 representative maps across 8x8, 16x16, 32x32, 64x64, non-square, corridors, no-resource, and high-unit-count maps;
   - UTT versions 1, 2, 3;
   - conflict policies 1, 2, 3;
   - full and partial observability (observer 0 and 1);
   - seeds 0-9;
   - action streams: random legal, random illegal, all-move, produce-heavy, harvest/return, attack-focused, and mixed.
   A few hundred episodes are enough; the fuzzer provides scale.

### 6.3 Phase C: Differential fuzzing

- Rust generates random initial states and action streams (valid and invalid), plus edge cases: 1x1 maps, units on borders, full boards, zero HP, negative player resources, duplicate IDs, overlapping units.
- Java applies the same stream and emits hashes. Rust replays and compares.
- Start with **100k transitions** in PR CI and run **10M+ transitions nightly**.
- Shrink failures automatically: persist the scenario and action prefix, then minimize.
- Cover both `issue` (to exercise conflicts/cancellations) and `issueSafe` (to exercise legality substitution).
- Always include `cycle` after issue; test multi-cycle ETA behavior, deaths during a cycle, produce/harvest resource timing, and unit removal during iteration.

### 6.4 Phase D: Episode and AI cross-play

- Scripted policies in Rust (Passive, random legal, fixed action list) vs the same policies in Java; compare every cycle.
- Java AI cross-play: run a Java bot (RandomAI, WorkerRush, etc.) against the Rust engine through the bridge; compare the resulting game with a Java-engine game fed the same action stream. This validates execution, not AI parity.
- If specific bots are ported, feed identical `(player, state)` fixtures to Java and Rust bots and compare `PlayerAction` exactly (including order), then compare full games.

### 6.5 Phase E: Python/RL parity

- Generate fixtures from `JNIGridnetClient` for reset + N steps: observation tensors, masks, rewards, dones, info.
- Compare Rust/PyO3 outputs elementwise. Shapes must match:
  - Java `getVectorObservation` returns feature-major `[6][H][W]` (full) or `[8][H][W]` (partial); if the Python wrapper transposes to channel-last, preserve the existing layout in the compatibility layer;
  - masks: `[H][W][1 + 6 + 4 + 4 + 4 + 4 + num_unit_types + max_attack_range^2]`, indexed `[y][x]` (as in `JNIGridnetClient`);
  - rewards/dones as in `RewardFunctionInterface`.
- Run a `gym-microrts` smoke training script against the Rust backend with a fixed seed and compare the first episode's returns/length to the Java backend.
- Measure `env.step` throughput including Python conversion, not just raw cycles.

### 6.6 CI gates

- `cargo test --workspace` (unit + map loading + trace replay).
- `cargo clippy -- -D warnings`, `cargo fmt --check`.
- `microrts-cli verify corpus/golden` on every PR.
- Short differential fuzz on PR; long fuzz nightly.
- Python wheel build + parity fixtures on Linux/Windows/macOS.
- Java reference job (JDK 8 + Ant) regenerates the golden manifest; a mismatch means either the Rust engine changed or the reference is not frozen.

---

## 7. Performance plan

### 7.1 Baseline first (Phase 0)

Measure the Java engine before writing optimized Rust. Use the same machine, maps, seeds, and 5,000-cycle episodes:

- headless `RandomAI` vs `RandomAI`, `PassiveAI` vs `RandomAI`, and a scripted no-op policy;
- map sizes: 8x8, 16x16, 32x32, 64x64;
- metrics: cycles/sec, full episodes/sec, `GameState.clone()` ops/sec, `PlayerActionGenerator` actions/sec on representative states, `getVectorObservation` calls/sec, RSS, GC time;
- Java: JDK 8, `-server -Xmx4g`, 20k-step warmup, 10 repetitions, report median and p99;
- Rust: `--release`, `lto = "fat"`, `codegen-units = 1`, same protocol.

Do not publish speed claims before this baseline exists.

### 7.2 Hot paths and intended fixes

| Hot path | Current Java issue | Rust change | Expected effect |
|---|---|---|---|
| `getUnitAt(x,y)` | Linear scan over all units; called from attack/harvest/return/produce/`free`/`issueSafe`. | Occupancy grid `Vec<Option<UnitId>>`, O(1). | Largest win on 16x16+; 2-10x on unit-heavy maps. |
| `free` / `getAllFree` | Scans all units and action reservations; allocates 2D arrays. | Occupancy + reservation bitset; reusable `FreeGrid`. | 2-5x. |
| `Unit.getUnitActions` | Scans all units to find four neighbors. | O(1) neighbor lookups via occupancy. | 2-5x. |
| `PlayerActionGenerator` | `LinkedList`, `ResourceUsage` clones, linear position `contains`. | `SmallVec`, inline `ResourceUsage`, bitset reservations, lazy iterator. | 2-4x. |
| `GameState.clone` | Clones every object; GC pressure; used per MCTS node. | Compact structs, `Arc<Terrain>`, `IndexMap`, `clone_from` reuse. | 5-20x. |
| Observations | Allocates/caches 4D arrays; JNI conversion. | Reusable `i32` buffer; zero-copy NumPy; batch API. | 2-5x. |
| Step loop | JNI crossings, reflection, GC. | Native Rust env, batched environments, `rayon`, GIL release. | 3-10x end-to-end. |

### 7.3 Optimization order

1. **Correctness with the occupancy index from day one.** It is simple enough to validate with a debug linear-scan oracle, and it fixes the worst algorithmic issue early.
2. **Remove per-step allocations:** `SmallVec` for actions and positions, precomputed unit-type stats, reusable observation/mask buffers.
3. **Action generation:** avoid materializing all `PlayerAction`s; expose an iterator; use a bitset for reserved tiles (maps up to 64x64: one `[u64; 64]` or `u64` for small maps); reuse generator buffers.
4. **Cloning:** benchmark `clone` separately; consider `clone_from` with capacity reuse; for MCTS, evaluate an apply/undo or persistent-state backend only after the reference implementation is stable.
5. **Observations:** fill contiguous planes, use slice operations, then SIMD for visibility if profiling justifies it.
6. **Batching:** `Vec<GameState>` + `rayon::par_iter`; Python `allow_threads`; avoid returning Python lists per step.
7. **Do not use unsafe or SIMD before the conformance suite passes.** Every optimization must be validated by the same corpus.

### 7.4 Provisional targets

Set after Phase 0; initial engineering goals:

| Metric | Goal vs Java |
|---|---|
| Cycles/sec, 8x8 | >= 3x |
| Cycles/sec, 16x16 | >= 5x |
| Cycles/sec, 64x64 | >= 10x |
| `GameState::clone` | >= 10x |
| Action generation | >= 3x |
| Observation extraction | >= 3x |
| `env.step` from Python (incl. conversion) | >= 3x |
| Peak RSS per env | <= Java |

If the targets are not met after Phase 4, profile before adding architectural complexity. The occupancy grid and allocation removal should be enough for the first release.

### 7.5 What not to do for speed

- Do not turn durative actions into instantaneous ones. The engine is real-time: actions have ETA, units stay busy, and `cycle` advances time. Changing this breaks the game and the RL semantics.
- Do not switch to a turn-based loop, skip idle cycles, or batch multiple game cycles into one step. `getNextChangeTime` and ETA-based availability depend on the exact cycle sequence.
- Do not replace `issueSafe` with a cheaper validator that changes substitution/cancellation rules, even if it accepts the same actions.
- Do not use `HashMap` iteration anywhere order is observable (conflict checks, cycle execution, serialization).
- Do not use floating point for time, positions, HP, or resources. All transition math is integer.
- Do not maintain a "fast" implementation and a "correct" implementation. One core, validated by the corpus; optimize inside it.

A useful throughput model:

```text
env_steps/s = 1 / (issue + execute + observation + mask + reward + binding)
```

Measure each term separately. Batching amortizes binding and observation costs; fixing `getUnitAt` and clone costs improves the simulation term for every workload.

---

## 8. Phased roadmap

Durations assume one experienced Rust engineer; two engineers can parallelize Phase 1 I/O and Phase 2 semantics, and Phase 3 observations.

| Phase | Duration | Deliverables | Exit gate |
|---|---:|---|---|
| **0. Reference freeze and harness** | 1 week | Tag the Java snapshot; `tools/reference` canonical dumper/replayer; seed hooks; 280-trace + generated corpus; canonical hash spec; Java baseline benchmark. | Reproducible Java runs; corpus manifest checked in; baseline numbers documented. |
| **1. Data model and formats** | 2 weeks | Cargo workspace; `UnitTypeTable` (v1-v3, policies); `Unit`, `Player`, `PhysicalGameState`; XML/JSON/zip map and trace I/O; terrain compression quirks. | All 140 maps load; round-trip golden tests; malformed-input tests. |
| **2. Simulation semantics** | 3 weeks | `UnitAction`, `ResourceUsage`, `PlayerAction`, `GameState` (`issue`, `issueSafe`, `cycle`, `free`, integrity, clone); `JavaRandom`; all conflict policies. | 280/280 traces replay with matching snapshots; 100k differential transitions; all trap tests pass. |
| **3. Action generation and observations** | 2 weeks | Exact `getUnitActions` ordering; `PlayerActionGenerator` (size, next, random, index, cutoff); full/partial `getVectorObservation`; masks; vector-action conversion; reward functions. | Zero diffs on 1M+ transitions; action/mask/vector equality on random states; PO parity. |
| **4. Bindings and integration** | 2-3 weeks | PyO3/NumPy env (`reset`, `step`, masks, rewards, UTT); C ABI; Java bot bridge; CLI runner; packaging. | Existing training script runs with the Rust backend; Python parity fixtures pass; performance targets measured; bridge plays a full Java-vs-Rust game. |
| **5. Hardening and release** | 1-2 weeks | Long fuzz, sanitizers/Miri where applicable, cross-platform CI, docs, migration guide, benchmark report. | 24h fuzz clean; release candidate; reproducible benchmarks; users can migrate. |

**Total:** 11-14 weeks (one engineer), 6-8 weeks (two), plus up to 2 weeks if the Java AI bridge must handle high-throughput training opponents.

### 8.1 Decision gates

- **After Phase 2:** do not start bindings unless trace equivalence is 100% and differential fuzzing is clean. Semantic drift found later is much more expensive.
- **After Phase 3:** freeze the core API; run the Python parity fixtures before optimizing.
- **After Phase 4:** if speed is below target, profile and choose one of: undo-based MCTS state, SoA/bitboard backend, or batched multithreading. Do not maintain two semantic implementations.
- **Before release:** licensing review and a clean-room check for copied code/comments from GPL sources (see below).

---

## 9. Bindings and AI compatibility

### 9.1 Python (primary target)

The current learning path uses `JNIGridnetClient` / `JNIAI`:

- `reset(player)`, `gameStep(int[][] action, int player)`, `getMasks(player)`, `sendUTT()`, `render()`, `close()`;
- observation `int[C][H][W]` from Java (`[6]` full, `[8]` partial), transposed by the Python wrapper if its API expects channel-last;
- masks `int[H][W][...]`, indexed `[y][x]`;
- `Response(observation, rewards, dones, info)`.

Recommended: a `microrts-py` crate using PyO3 + `numpy`, exposing:

```python
env = MicroRTSEnv(map="maps/8x8/basesWorkers8x8.xml", utt_version=2, ...)
obs = env.reset(player=0)
obs, rewards, dones, info = env.step(action, player=0)
mask = env.action_mask(player=0)
utt_json = env.utt_json()
```

- Match `JNIGridnetClient.gameStep` order: convert the external action (including `fillWithNones(..., 1)`), obtain the opponent action, `issueSafe` both, snapshot the pre-cycle trace entry if rewards need it, `cycle`, then compute rewards/dones from the post-state. Do not reorder issue/cycle.
- Action vectors use a flat tile index (`y * width + x`) in element 0, decoded with `% width` / `/ width`; keep that convention for compatibility.
- Return NumPy arrays backed by Rust-owned buffers where possible; avoid per-step Python objects.
- Release the GIL around simulation; support `Vec<MicroRTSEnv>` for batch self-play.
- Keep a `gym_microrts` compatibility layer that matches the existing spaces, dtypes, and mask layout. Coordinate with the Farama/MicroRTS-Py maintainers before changing package names.
- A C ABI (`microrts-ffi`) is useful for Julia/C++/other hosts and for a JNI shim, but PyO3 should be the direct path for Python.

### 9.2 Java AI bridge (for the unported zoo)

Do not port 40k lines of research AI just to run evaluation games.

- Keep the Java `microrts.jar` (or a trimmed jar) as a bot host.
- The Rust engine speaks the existing XML/JSON socket protocol used by `SocketAI` / `JSONSocketWrapperAI` / `XMLSocketWrapperAI`; or add a minimal bridge that sends canonical state JSON and receives `PlayerAction` JSON.
- For evaluation and tournament-style play, localhost TCP is fine. For high-throughput training, port only the opponent policies actually used (Random, Passive, WorkerRush, scripted rush) into a Rust `Policy` trait.
- Validate the bridge by replaying Java-vs-Java games through the Rust engine and comparing every cycle.

### 9.3 If AI parity is required

Port bots in this order, each behind its own conformance fixtures:

1. `RandomAI`, `RandomBiasedAI`, `PassiveAI` (baseline sanity).
2. Abstraction AIs (`WorkerRush`, `LightRush`, `RangedRush`, `HeavyRush`, `WorkerDefense`, ...) and pathfinding.
3. Evaluation functions (`SimpleEvaluationFunction`, `SimpleSqrtEvaluationFunction3`, ...).
4. Minimax/MCTS only if training needs them natively.

Every ported bot gets: identical-state fixture tests, action-order comparison, and full-game cross-play against Java. This is optional; the environment plan does not depend on it.

---

## 10. Testing matrix

| Axis | Values |
|---|---|
| Maps | 8x8, 16x16, 32x32, 64x64, non-square, corridors, no resources, high unit count |
| UTT | v1 original, v2 finetuned, v3 non-deterministic, custom JSON/XML |
| Conflict policy | cancel both, cancel random, cancel alternating |
| Observability | full, partial observer 0, partial observer 1 |
| Action source | traces, random legal, random illegal, scripted (move/produce/harvest/attack), AI-generated |
| Operations | `issue`, `issueSafe`, `cycle`, `forceExecuteAllActions`, `clone`, `cloneIssue` |
| Formats | XML, JSON, zipped XML, compressed and uncompressed terrain, malformed inputs |
| Platforms | Linux x86_64 (CI), Windows x86_64 (dev), macOS arm64 (CI) |
| RNG | deterministic default, seeded v3/random conflicts, unseeded only for smoke tests |

---

## 11. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Undocumented Java quirks cause subtle drift | High | Trap checklist, canonical hashes, 280-trace replay, differential fuzzing, line-by-line port. |
| Global static state (`next_ID`, RNG) | High | Per-env state by default; explicit `legacy_*` features; seed hooks; tests for both. |
| Object identity and shared mutable state | High | IDs and owned values in Rust; no `Rc<RefCell>` in the engine; filtered PO view; explicit sharing only via `Arc` for immutable data. |
| Performance work breaks equivalence | Medium | Correctness gates; every optimization runs the full corpus; keep a slow reference path in tests. |
| Scope creep into AI/GUI | High | Non-goals in writing; bridge instead of port; require a separate decision for each bot. |
| Python ecosystem coupling (JNI, `gym-microrts`) | Medium | PyO3 compatibility layer, fixture-based parity, coordinate with maintainers; keep the Java path working during migration. |
| GPLv3 obligations | Medium | Release the port under GPLv3, preserve notices, legal review before combining with permissive-licensed code. |
| Upstream is deprecated and frozen | Low | Tag the reference; own the fork; document that behavior targets this snapshot. |
| Schedule underestimation | Medium | Phase gates and 20% buffer; semantic archaeology is the largest unknown. |

---

## 12. Licensing and distribution

The repository is **GNU GPL v3**. A Rust port that is distributed and derived from this code is subject to the GPL: it must be licensed under GPLv3 (or a compatible copyleft), with source available and notices preserved. A clean-room reimplementation may change the analysis, but the safest path is to treat the port as a derivative work and release it under GPLv3. Get legal advice if the Rust engine must be combined with MIT/Apache-licensed Python packages or distributed as a proprietary service.

The `lib/bots/*.jar` files are third-party; do not redistribute them with the Rust port without checking their licenses. The Rust core does not need them.

---

## 13. First two weeks (concrete start)

**Week 1**

1. Tag the reference:
   ```powershell
   git tag java-reference-2026-12-07 72f2fd9
   ```
2. Create `docs/equivalence.md` with the canonical state encoding and the trap checklist in Section 5.1.
3. Add `tools/reference/DumpCanonical.java` and `tools/reference/ReplayScenario.java`; generate:
   - canonical hashes for all 280 traces;
   - 20 scripted episodes across 8x8/16x16, UTT v1/v2, full/partial obs.
4. Add seed hooks (test-only) for `UnitAction.r`, `GameState.r`, and `PlayerActionGenerator.r`; verify deterministic reruns.
5. Measure the Java baseline (cycles/sec, clone/sec, action-gen/sec, obs/sec, episode/sec) and check the numbers into `docs/benchmarks/java-baseline.md`.

**Week 2**

6. Scaffold the workspace:
   ```text
   rust/Cargo.toml
   rust/crates/microrts-core
   rust/crates/microrts-io
   rust/crates/microrts-cli
   ```
7. Implement `UnitTypeTable`, `Unit`, `Player`, `PhysicalGameState`, and XML/JSON map loading.
8. Make `microrts-cli load-maps maps/` pass for all 140 maps; add round-trip tests.
9. Implement the trace replay skeleton and run the first 10 traces; write every diff into `docs/equivalence.md` as a named test.
10. Re-estimate Phases 1-3 with the real diff rate; adjust the schedule before committing to bindings.

**Definition of a successful first milestone:** all maps load, 10+ traces replay with matching per-entry snapshots, and the Java baseline is reproducible. That proves the approach before the expensive semantic work begins.

---

## Appendix A: Core API inventory (port checklist)

| Java file | Rust target | Notes |
|---|---|---|
| `rts/GameState.java` | `state.rs` | Largest semantic surface; issue/cycle/clone/observations |
| `rts/PhysicalGameState.java` | `pgs.rs` | Terrain, units, players, grid quirks |
| `rts/UnitAction.java` | `action.rs` | Equality, ETA, execute, resource usage, masks |
| `rts/UnitActionAssignment.java` | `action.rs` | Unit + action + issue time |
| `rts/PlayerAction.java` | `player_action.rs` | Merge, fillWithNones, vector conversion |
| `rts/PlayerActionGenerator.java` | `action_generator.rs` | Lazy enumeration, random, index |
| `rts/ResourceUsage.java` | `resource_usage.rs` | Exact consistency semantics |
| `rts/PartiallyObservableGameState.java` | `observation.rs` | Filtering and 8-plane observation |
| `rts/Player.java` | `player.rs` | ID/resources |
| `rts/Trace.java`, `TraceEntry.java` | `microrts-io` | Zip/XML replay |
| `rts/GameSettings.java` | `microrts-cli` | Properties/CLI subset |
| `rts/units/Unit.java` | `unit.rs` | ID allocation, actions, clone |
| `rts/units/UnitType.java` | `unit_type.rs` | Stats, produces graph, JSON quirks |
| `rts/units/UnitTypeTable.java` | `unit_type.rs` | Versions, policies, lookup |
| `util/XMLWriter.java`, `Pair` | `microrts-io` | Writer compatibility |
| `ai/reward/*.java` | `microrts-core` or `microrts-py` | Reward parity for RL |
| `ai/jni/*.java` | `microrts-py` | Replace with PyO3 API |

## Appendix B: Existing assets

- Maps: `maps/` — 140 XML files across 8x8, 16x16, 24x24, 32x32, 48x48, 64x64, plus special maps.
- Traces: `data/traces/` — 280 zipped XML traces, ~4.4 MB.
- UTT examples: `utts/TestUnitTypeTable.json`, plus UTTs embedded in traces.
- Default config: `resources/config.properties`.
- Existing tests: `test/microrts/TestLoadingMaps.java`, `TestTracesIntegrity.java`, `TestPathfinding.java`.
- Build: `build.xml` (Ant, Java 8); CI: `.github/workflows/tests.yml`.
- License: GPLv3 (`LICENSE`).

## Appendix C: Suggested Rust dependencies

| Crate | Use |
|---|---|
| `indexmap` | `LinkedHashMap`-compatible action map |
| `smallvec` | Actions and resource positions |
| `thiserror` | Typed errors |
| `quick-xml` / `roxmltree` | XML parsing |
| `serde` + `serde_json` | JSON (I/O only, not core hot path) |
| `zip` | Trace archives |
| `criterion` | Benchmarks |
| `proptest` / `arbitrary` | Fuzzing and shrinking |
| `rayon` | Batch environments |
| `pyo3`, `numpy` | Python bindings |
| `sha2` | Canonical state hashes |
| `dhat` / `heaptrack` | Allocation profiling |

Do not add `rand` to the core for simulation; implement `JavaRandom` so nondeterministic modes can match Java when seeded. `rand` can be used for test data generation outside the engine.

## Note on DeepSeek versions
Opencode DeepSeek V4.1 Flash Free was used for plan generation and implementation up to around the end of phase 3, from then DeepSeek V4.1 Flash 1017
