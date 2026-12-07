# MicroRTS Java-to-Rust Migration Plan

## 1. Objectives & Locked Decisions

This plan migrates MicroRTS from Java to Rust with two primary goals:

1. **Environment Speed:** Maximize single-environment step rate, vectorized parallel rollout throughput, pathfinding speed, and Python/NumPy FFI efficiency (eliminating JVM/JPype marshalling, pointer-chasing, and per-step allocations).
2. **Exact Equivalence:** Default strictly to Java-equivalent behavior across simulation rules, observation tensors, GridNet action masks, reward shaping, pathfinding tie-breaking, map/trace loading, and scripted AI bots—verified continuously via automated differential testing against the Java engine.

### Locked Scope & Design Decisions

1. **Equivalence Default:** `CompatibilityMode::JavaExact` is the default everywhere (including Java's pre-cycle `PartiallyObservableGameState` observation quirk and existing reward/pathfinding edge cases), with an opt-in `CompatibilityMode::Corrected` mode for clean post-cycle PO observations or bug fixes.
2. **Primary Milestone (Phases 1–3):** Deliver `microrts-core`, `microrts-ai` (pathfinding, abstraction layer, the full suite of simpler/scripted AIs, plus tournament-grade rule-based bots `CoacAI` and `mayari` for reproducibility and RL benchmarks), `microrts-env` (`Rayon` vectorized runner + rewards + optional headless pixel renderer), and `microrts-py`. Defer search AIs (`NaiveMCTS`, `UCT`, `AHTN`, DSL, Bayesian) and remaining tournament bots (`Droplet`, `MixedBot`, `TiamatBot`, `GRojoA3N`, `Izanagi`) to **Phase 4**.
3. **Dual Python Interfaces (`microrts-py`):** Expose **both**:
   - A **1:1 drop-in `MicroRTS-Py` API** (`JNIGridnetVecClient`, `JNIGridnetClient`, `JNIGridnetClientSelfPlay`, `JNIBotClient` signatures and shapes: observations `[N, C, H, W]`, masks `[N, H, W, M]`).
   - A **native Gymnasium `VectorEnv` API** (`reset`, `step` returning `(obs, reward, terminated, truncated, info)` with optional fused Rust-side one-hot binarized tensors).
4. **External Competition JAR Bots (`lib/bots/*.jar`):** Audit results from GitHub (details in Section 7): 5 bots have public GitHub source repositories (`Coac`, `Droplet`, `mayariBot`, `MixedBot`, `TiamatBot`), while 2 (`GRojoA3N`, `Izanagi`) are compiled JAR-only. `CoacAI` and `mayari` are promoted into the **initial Phase 2–3 migration and test gates**; the remaining 3 source-available bots and 2 JAR-only bots use an optional Java socket/IPC bridge during Phases 1–3, with JAR-only bots revisited for potential decompilation after the core migration completes.

### Local Environment Status

- **Available in `PATH`:** `OpenJDK 21.0.6`, `Python 3.13.4`.
- **Action needed before Phase 1:** Install/add Rust (`rustup`, `cargo`, `rustc`) and `maturin` to `PATH`. Java baseline compilation/testing can run directly via `javac`/`java` (since `ant` is not installed).

---

## 2. Target Rust Workspace Architecture

Keep the existing Java sources intact during migration so Java serves as the live differential oracle, and add a Cargo workspace:

```text
Cargo.toml
crates/
├── microrts-core/   # Engine: UnitTypeTable, PhysicalGameState, GameState, PO state, Actions, Traces, XML/JSON
├── microrts-ai/     # Pathfinding (A*, BFS, Greedy, FloodFill), AbstractionLayerAI, scripted & search bots
├── microrts-env/    # RL env wrappers (GridnetEnv, SelfPlayEnv, BotEnv, Rayon VecEnv), rewards, pixel renderer
├── microrts-py/     # PyO3 + maturin + numpy: drop-in JNIGridnetVecClient shim + Gymnasium VectorEnv
└── microrts-oracle/ # Differential test harness driving Java reference vs. Rust over stdio/JSON/traces
```

```mermaid
flowchart LR
    PyA["MicroRTS-Py Drop-in Shim"] --> PyBind["crates/microrts-py"]
    PyB["Gymnasium VectorEnv API"] --> PyBind
    PyBind -->|"Zero-copy / contiguous NumPy"| Env["crates/microrts-env"]
    Env -->|"Rayon parallel VecEnv"| Core["crates/microrts-core"]
    Env --> AI["crates/microrts-ai"]
    AI --> Core
    Oracle["crates/microrts-oracle"] -->|"Step-by-step diff"| Core
    Oracle -->|"Step-by-step diff"| AI
    Oracle -->|"Subprocess oracle"| Java["Java Reference (src/rts, src/ai, src/tests)"]
```

---

## 3. Performance Architecture vs. Java Bottlenecks

Direct inspection of `src/rts/` and `src/tests/` identifies the main Java bottlenecks and the Rust representations needed to eliminate them **without** altering iteration order or tie-breaking:

| Component | Java Bottleneck Observed | Rust High-Speed Design | Equivalence Constraint |
| :--- | :--- | :--- | :--- |
| **Unit list & spatial lookup** | [PhysicalGameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/PhysicalGameState.java#L46-L262) uses `LinkedList<Unit>`; `getUnitAt(x, y)` scans linearly. | Flat `grid: Vec<i32>` (`width * height`, `-1` empty or slot index) for $O(1)$ lookup **plus** insertion-ordered `active_units: Vec<SlotId>`. | Never use `swap_remove` on `active_units`. Unit-scan tie-breakers in `Unit::getUnitActions` and scripted AIs rely on Java `LinkedList` insertion order. |
| **Action assignments** | [GameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/GameState.java#L42-L568) uses `LinkedHashMap<Unit, UnitActionAssignment>`. | Store `Option<UnitActionAssignment>` inline inside each `Unit` slot ($O(1)$, zero hashing) + compact `action_order: Vec<SlotId>`. | `GameState.cycle()` executes ready actions in `LinkedHashMap` insertion order (`pa1` then `pa2`); replacing an existing key preserves insertion order. |
| **Resource reservations & `free(x, y)`** | [ResourceUsage.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/ResourceUsage.java#L12) allocates `LinkedList<Integer>`; [GameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/GameState.java#L191-L207) scans all units and `unitActions` per `free(x, y)` call. | Inline `UnitResourceUsage { reserved_pos: Option<u32>, cost: i32, player: i8 }` (zero heap alloc) + generation-stamped `reserved_grid: Vec<u32>` ($O(1)$ clear via `stamp_id++`). | Must preserve [ResourceUsage.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/ResourceUsage.java#L31-L50) semantics, including its negative-resource guard. |
| **State cloning** | [GameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/GameState.java#L591-L610) runs `pgs.getUnits().indexOf(u)` inside a loop—$O(N^2)$ over `LinkedList`. | `Arc<Terrain>` (immutable shared terrain) + contiguous `Vec` cloning ($O(U)$ `memcpy`). | Keep `next_unit_id` per `GameState` (not global `static`) so parallel envs stay deterministic and contention-free. |
| **Pathfinding (`A*` / `BFS`)** | [AStarPathFinding.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/ai/abstraction/pathfinding/AStarPathFinding.java#L31-L291) uses boxed `Boolean[][]`, `System.arraycopy`, and $O(U + A)$ `gs.free` per neighbor. | Reusable pre-allocated flat workspace (`stamp: Vec<u32>`, `closed_parent: Vec<i32>`, `g_cost: Vec<u32>`) reading `grid` + `reserved_grid` in $O(1)$. | **Critical:** Neighbor order (`UP, RIGHT, DOWN, LEFT`), goal check (`dx^2 + dy^2 <= range^2`), and LIFO tie-breaking on equal `f = g + h` ([AStarPathFinding.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/ai/abstraction/pathfinding/AStarPathFinding.java#L109)) must match identically. |
| **Vectorized RL step & FFI** | [JNIGridnetVecClient.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/tests/JNIGridnetVecClient.java#L213-L297) runs single-threaded, clones `PhysicalGameState` into `TraceEntry` every step ([JNIGridnetClient.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/tests/JNIGridnetClient.java#L182-L184)), re-parses XML on `reset()`, and boxes `int[][][][]` across JPype. | Cache parsed `MapTemplate`s; compute reward deltas lazily without cloning `PGS` unless trace capture is requested; write directly into flat `[N, ...]` NumPy-backed buffers; parallelize envs via `rayon`. | Preserve `JNIGridnetVecClient` auto-reset contract in drop-in mode: when `done[0] || envSteps >= maxSteps`, return **terminal** `reward`/`done` (`done[0] = true`) paired with the **new reset** `observation`. |

---

## 4. Known Java Semantics & Quirks Preserved Under `JavaExact`

`CompatibilityMode::JavaExact` (default) will explicitly reproduce the following Java behaviors observed in the source, while `CompatibilityMode::Corrected` allows opting into cleaner semantics:

1. **Same-tick execution snapshot in `GameState.cycle()`:** [GameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/GameState.java#L556-L568) snapshots `readyToExecute` *before* executing any action, so a unit killed earlier in the same cycle still executes its own ready action that tick.
2. **Conflict cancellation vs. `TraceEntry`:** In [GameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/GameState.java#L294-L297), canceling a newly conflicting action replaces the local loop pair `p = new Pair<>(...)` without mutating `pa.actions`. `TraceEntry` (which feeds `AttackRewardFunction`, `ResourceGatherRewardFunction`, and `Produce*RewardFunction`) therefore sees the uncancelled `PlayerAction`, while `unitActions` gets `TYPE_NONE` with duration `min(eta1, eta2)`. Preserve `unitCancelationCounter` parity across `issue()` and `clone()`.
3. **`PartiallyObservableGameState` observation timing in `JNIGridnetClient`:** [JNIGridnetClient.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/tests/JNIGridnetClient.java#L164-L201) and [JNIGridnetClientSelfPlay.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/tests/JNIGridnetClientSelfPlay.java#L161-L188) construct `player1gs` *before* `gs.cycle()` and pass that pre-cycle snapshot to `ai1.getObservation(...)` after `cycle()`, while `getMasks(player)` queries the full `gs`/`pgs`. Default to `JavaExact` (pre-cycle PO observation) and support `PostCyclePO` under `Corrected`.
4. **Observation & mask indexing details:**
   - [GameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/GameState.java#L949-L951): Player plane writes `((u.player + player) % 2) + 1` (`1` = self, `2` = opponent, `0` = neutral/empty); unit type plane writes `type.ID + 1`. Raw observation tensor axis order is `[C, H, W]` (`[6, H, W]` observable, `[8, H, W]` partial obs), matching Java's `[feature][Y][X]`.
   - [PartiallyObservableGameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/PartiallyObservableGameState.java#L145-L151): `opponentVisibilityMatrix` (channel 7) is computed strictly from *visible* enemy units.
   - [Unit.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/units/Unit.java#L475-L516): `getUnitActions` (used by `UnitAction.getValidActionArray` / `getMasks`, shape `[H, W, 1 + 6 + 4*4 + numUnitTypes + (2*maxAttackRange+1)^2]`) checks `pgs.getTerrain == TERRAIN_NONE && pgs.getUnitAt == null` (ignoring `unitActions` reservations), whereas [PlayerAction.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/PlayerAction.java#L400-L415) (`fromVectorAction`) greedily filters actions against `ResourceUsage` in caller order.
5. **Known quirks in existing Java classes:**
   - [CloserToEnemyUnitRewardFunction.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/ai/reward/CloserToEnemyUnitRewardFunction.java#L23) queries `"Base"` (identical to `CloserToEnemyBaseRewardFunction`).
   - [UnitType.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/units/UnitType.java#L227-L228) `updateFromJSON` reads `"produceTime"` for `harvestTime` and skips `"returnTime"`; [UnitTypeTable.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/units/UnitTypeTable.java#L126-L131) `VERSION_NON_DETERMINISTIC` leaves `base.produceTime` at `10`.
   - [GreedyPathFinding.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/ai/abstraction/pathfinding/GreedyPathFinding.java#L69) checks `min_d <= range` instead of `range * range`.
   - [PhysicalGameState.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/rts/PhysicalGameState.java#L468-L482) `equivalents()` checks only `type`, `hitpoints`, `x`, `y`. Implement both `java_equivalents()` and strict `deep_eq()`.
6. **Deterministic RNG parity:** Provide an `Rng` trait with `JavaRandom` (exact 48-bit LCG matching `java.util.Random`) for cross-language equivalence tests on stochastic modes (`VERSION_NON_DETERMINISTIC`, `MOVE_CONFLICT_RESOLUTION_CANCEL_RANDOM`, `RandomAI`, `RandomBiasedAI`), alongside fast `Xoshiro256PlusPlus` / `SmallRng` for RL training.

---

## 5. Phased Implementation Plan & Verification Gates

### Phase 0 — Toolchain, Workspace Setup & Baseline Harness

1. Install/configure `rustup` (`cargo`, `rustc`) and `maturin` for Python `3.13`.
2. Initialize the Cargo workspace (`microrts-core`, `microrts-ai`, `microrts-env`, `microrts-py`, `microrts-oracle`).
3. Build and run a Java baseline harness via `javac`/`java` (including `lib/bots/Coac.jar` and `lib/bots/mayariBot.jar` on the classpath) covering:
   - Existing unit tests: [TestLoadingMaps.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestLoadingMaps.java), [TestPathfinding.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestPathfinding.java), [TestTracesIntegrity.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestTracesIntegrity.java).
   - Baseline SPS benchmarks on `JNIGridnetVecClient` (`N=1` and `N=24` on `8x8`, `16x16`, `24x24`, including `CoacAI` and `mayari` opponents).
   - Fetch/cross-check `Coac/coac-ai-microrts` and `barvazkrav/mayariBot` source behavior against `lib/bots/Coac.jar` and `lib/bots/mayariBot.jar` (specifically confirming `CoacAI.reset()` parity from commit `91234ea`).
   - A lightweight Java stdio oracle driver for step-by-step differential testing.

**Gate 0:** Java baseline tests pass and baseline throughput numbers are recorded.

---

### Phase 1 — Core Simulation Engine (`crates/microrts-core`)

1. **Types & Serialization:**
   - Port `UnitType`, `UnitTypeTable` (versions `1`, `2`, `3`; conflict strategies `1`, `2`, `3`; XML + JSON via `quick-xml` / `serde_json`), and `Player`.
   - Port `PhysicalGameState` including compressed (`A`/`B` RLE) and uncompressed terrain parsing/serialization, XML + JSON loaders, and cached immutable `MapTemplate`s.
2. **State, Actions & Observability:**
   - Port `Unit`, `UnitAction` (`from_vector_action`, `get_valid_action_array`, `execute`, `eta`), `UnitActionAssignment`, `ResourceUsage`, `PlayerAction` (`from_vector_action`, `fill_with_nones`, `cartesian_product`), and `PlayerActionGenerator`.
   - Implement `GameState` (flat `grid`, insertion-ordered `active_units` and `action_order`, stamped reservation buffer, `issue`, `issue_safe`, `cycle`, `clone`, `get_vector_observation` `[6, H, W]`) and `PartiallyObservableGameState` (`observable`, `get_vector_observation` `[8, H, W]`).
   - Port `Trace` and `TraceEntry` (XML + `.zip`).

**Gate 1 (Equivalence):**
- Load 100% of XML maps in `maps/` (including 128x112 `BroodWar/` maps) and verify exact terrain, player, and unit parity with Java.
- Replay 100% of `.zip` traces in `data/traces/` (mirroring [TestTracesIntegrity.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestTracesIntegrity.java)) and assert bit-exact state match on every frame.
- Differential fuzzing (`10,000+` random/valid action steps across `8x8`, `16x16`, `24x24`, `BroodWar`, UTT `1`/`2`/`3`, all conflict policies, full & partial observability) verifying identical `GameState`, `getVectorObservation`, `getMasks`, and `fromVectorAction`.

---

### Phase 2 — Pathfinding, Abstraction Layer & Simpler/Scripted AIs (`crates/microrts-ai`)

1. **Pathfinding (`PathFinding` trait):**
   - Port `AStarPathFinding`, `BFSPathFinding`, `GreedyPathFinding`, and `FloodFillPathFinding` with flat stamped workspaces and exact Java neighbor order and tie-breaking.
2. **Abstraction Layer:**
   - Port `AbstractionLayerAI` (preserving `LinkedHashMap` insertion order of unit `AbstractAction`s) and `AbstractAction` (`Move`, `Train`, `Build`, `Harvest`, `Attack`, `Idle`).
3. **Full Simpler & Scripted AI Suite (for Reproducibility & RL Training):**
   - **Stateless & Stochastic Baselines:** `PassiveAI`, `RandomAI`, `RandomBiasedAI`, `RandomBiasedSingleUnitAI`.
   - **Primary Rush & PO Scripted Bots:** `WorkerRush`, `LightRush`, `HeavyRush`, `RangedRush`, `POWorkerRush`, `POLightRush`, `POHeavyRush`, `PORangedRush`.
   - **Extended Deterministic Abstraction Bots:** `EconomyRush`, `EconomyRushBurster`, `SimpleEconomyRush`, `EconomyMilitaryRush`, `EMRDeterministico`, `WorkerDefense`, `LightDefense`, `HeavyDefense`, `RangedDefense`, `CRush_V1`, `CRush_V2`.
   - **Rule-Based Competition Benchmarks (from GitHub source + JAR oracle):**
     - `CoacAI` (`ai.coac.CoacAI` + `AbstractionLayerAIWait1` and `CoacAttack`, `HarvestReturn`, `BuildModified`, `TrueIdle`, `TrainDirection`, `AttackPosition` from [`Coac/coac-ai-microrts`](https://github.com/Coac/coac-ai-microrts)), ensuring `reset()` matches `lib/bots/Coac.jar`.
     - `mayari` (`mayariBot.mayari` from [`barvazkrav/mayariBot`](https://github.com/barvazkrav/mayariBot)), verified directly against `lib/bots/mayariBot.jar`.

**Gate 2 (Equivalence & Microbenchmarks):**
- Port [TestPathfinding.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestPathfinding.java) and run exhaustive differential pathfinding checks across all maps and random `(unit, dest, range, ru)` queries for `A*`, `BFS`, `Greedy`, and `FloodFill` — assert 100% identical distance and `UnitAction`.
- Run full `N × N` round-robin deterministic bot matches (including `CoacAI` and `mayari` vs. all scripted bots and mirror matches) across representative maps (`8x8`, `10x10`, `12x12`, `16x16`, `24x24`, `32x32`) in both Java and Rust, asserting **zero frame-by-frame divergence** across up to 5,000 cycles per match.
- Verify `CoacAI` and `mayari` `reset()` / `clone()` multi-episode state isolation across consecutive episodes without re-instantiation.
- Run seeded `JavaRandom` differential matches for `RandomAI`, `RandomBiasedAI`, and `RandomBiasedSingleUnitAI`.
- Benchmark `AStarPathFinding`, `GameState::clone`, `GameState::cycle`, and `CoacAI`/`mayari` `get_action` via `criterion`.

---

### Phase 3 — Vectorized RL Environment, Dual Python APIs & Rendering (`crates/microrts-env`, `crates/microrts-py`)

1. **Rewards & Evaluation:**
   - Port `RewardFunction` trait and all 8 reward functions (`WinLoss`, `ResourceGather`, `ProduceWorker`, `ProduceBuilding`, `ProduceCombatUnit`, `Attack`, `CloserToEnemyBase`, `CloserToEnemyUnit`) plus `SimpleEvaluationFunction` (used by `JNIAI`).
   - Compute rewards directly without cloning `PhysicalGameState` into `TraceEntry` unless trace capture is requested.
2. **Vectorized Runner (`microrts-env`):**
   - Implement `GridnetEnv` (RL vs. bot), `GridnetSelfPlayEnv` (RL vs. RL), `BotEnv` (bot vs. bot), and `GridnetVecEnv` with `rayon` thread-pool parallelism.
   - Pre-allocate contiguous buffers (`[N, C, H, W]` observations, `[N, H, W, M]` action masks, `[N, R]` rewards/dones).
   - Add optional fused Rust-side one-hot binarization (avoiding Python tensor expansion overhead) and a lightweight headless software pixel renderer matching [PhysicalGameStatePanel.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/src/gui/PhysicalGameStatePanel.java#L31-L72) color schemes for `render(return_pixels=true)`.
3. **Dual Python Bindings (`microrts-py` via `PyO3` + `maturin` + `numpy`):**
   - **Drop-in `MicroRTS-Py` API:** Expose `JNIGridnetVecClient`, `JNIGridnetClient`, `JNIGridnetClientSelfPlay`, `JNIBotClient` with compatible constructor parameters and methods (`reset`, `gameStep`, `getMasks`, `sendUTT`, `render`, `close`), defaulting to `JavaExact`.
   - **Native Gymnasium `VectorEnv` API:** Expose a `MicroRTSVectorEnv` / `Gymnasium` wrapper supporting `reset(seed, options)`, `step(actions) -> (obs, reward, terminated, truncated, info)` (separating win/loss `terminated` from `max_steps` `truncated`, providing `final_observation` / `action_mask`), and configurable raw vs. one-hot observation modes.

**Gate 3 (End-to-End Equivalence & Speedup):**
- Differential rollout suite: drive identical fixed/seeded action trajectories through Java `JNIGridnetVecClient` and `microrts-py`'s drop-in client across single-agent (including vs. `CoacAI`, `mayari`, `WorkerRush`, `LightRush`), self-play, and bot-vs-bot modes (`partialObs = false` and `true`), asserting exact equality on `observation`, `masks`, `reward`, `done`, and auto-reset boundary transitions.
- Gymnasium API compliance check (`gymnasium.utils.env_checker` / VectorEnv contract tests).
- End-to-end Python benchmark (`N ∈ {1, 8, 24, 64}` envs across `8x8`, `16x16`, `32x32`, `64x64` maps vs. `PassiveAI`, `WorkerRush`, `LightRush`, `CoacAI`, `mayari`, and `SelfPlay`) comparing Rust `PyO3` against Java `JNIGridnetVecClient` via JPype.

---

### Phase 4 — Search AIs, External Tournament Bots & Optimization Pass

1. **Evaluation & Search AIs:**
   - Port remaining evaluation functions (`SimpleSqrtEvaluationFunction{,2,3}`, `SimpleOptEvaluationFunction`, `LanchesterEvaluationFunction`) and search AIs (`NaiveMCTS`, `UCT`, `DownsamplingUCT`, `UCTUnitActions`, `MonteCarlo`, `PortfolioAI`, `PGSAI`, `IDABCD`, `IDRTMinimax*`, `PuppetSearch*`, `LSI`, `AHTNAI`).
2. **Remaining External Tournament JAR Bots (`lib/bots/*.jar`) — Follow-Up Plan:**
   - Provide an optional local socket/subprocess bridge matching `src/ai/socket/` JSON protocol for running remaining Java JAR bots (`Droplet.jar`, `MixedBot.jar`, `TiamatBot.jar`, `GRojoA3N.jar`, `Izanagi.jar`).
   - Port remaining source-available tournament bots (`Droplet`, `MixedBot`, `TiamatBot`) to Rust if needed beyond the RL baseline (`CoacAI` and `mayari` are already ported in Phase 2).
   - **Post-Migration Follow-Up:** Revisit the JAR-only bots (`GRojoA3N.jar` and `Izanagi.jar`), and verify version parity between the other public GitHub repos and `lib/bots/` (consider Java decompilation via CFR/Fernflower after core migration if native Rust versions are desired).
3. **Profiling & Low-Level Tuning:**
   - Profile with `cargo flamegraph` / `samply` / `perf`; optimize mask zeroing (SIMD/bitsets), compact unit packing, and `VecEnv` thread chunking.

---

## 6. Verification & Benchmark Matrix

| Verification Target | Java Reference | Rust Target | Pass Criterion |
| :--- | :--- | :--- | :--- |
| Map loading | [TestLoadingMaps.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestLoadingMaps.java) | `microrts-core` integration tests | 100% of XML maps in `maps/` match terrain, players, and initial units |
| Trace replay | [TestTracesIntegrity.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestTracesIntegrity.java) | `microrts-core` trace replay tests | 100% of `.zip` traces in `data/traces/` match frame-by-frame states |
| Pathfinding parity | [TestPathfinding.java](file:///c:/Users/Ruizhe/Desktop/workspace/MicroRTS/test/microrts/TestPathfinding.java) | `microrts-oracle` diff suite | 100% identical distance & `UnitAction` across random queries on all maps |
| Simpler, scripted & RL-benchmark AIs | `PassiveAI`, `Random*`, `*Rush`, `PO*`, `Economy*`, `*Defense`, `CRush*`, `Coac.jar`, `mayariBot.jar` | `microrts-oracle` round-robin suite | 0 frame-by-frame divergence across 5,000-cycle matches, `reset()` multi-episode tests, and seeded RNG runs |
| RL VecEnv parity | `JNIGridnetVecClient` (single vs. bots/`Coac`/`mayari`, self-play, bot-vs-bot) | `microrts-py` diff suite | Bit-exact `obs`, `masks`, `reward`, `done`, and auto-reset transitions |
| Throughput & latency | Java `JNIGridnetVecClient` baseline | `criterion` + Python E2E bench | Measured speedup in single/vec SPS, `A*` µs, `clone()` ns, and raw vs. one-hot Python steps/sec |

---

## 7. External Bot JAR Audit (`lib/bots/*.jar`)

Inspected class layouts inside `lib/bots/*.jar` and searched GitHub for original sources:

| JAR in `lib/bots/` | Main Package / Classes Observed | GitHub Source Repository Status | Post-Migration Action |
| :--- | :--- | :--- | :--- |
| `Coac.jar` | `ai/coac/CoacAI` (+ `CoacAttack`, `HarvestReturn`, `BuildModified`, `TrueIdle`, `TrainDirection`, `AttackPosition`) | **Found:** [`Coac/coac-ai-microrts`](https://github.com/Coac/coac-ai-microrts) | **Included in Phase 2–3** (verify `reset()` parity with `Coac.jar` from commit `91234ea`). |
| `Droplet.jar` | `GNS/Droplet`, `GNS/GuidedGreedyNaiveMCTS`, `GNS/EconomyLightRush` | **Found:** [`zuozhiyang/Droplet`](https://github.com/zuozhiyang/Droplet) | Port in Phase 4 or run via Java socket bridge. |
| `mayariBot.jar` | `mayariBot/mayari` | **Found:** [`barvazkrav/mayariBot`](https://github.com/barvazkrav/mayariBot) | **Included in Phase 2–3** (verified against `mayariBot.jar`). |
| `MixedBot.jar` | `ai/JZ/MixedBot`, `ai/JZ/configurablescript/*` | **Found:** [`AmoyZhp/MixedBotmRTS`](https://github.com/AmoyZhp/MixedBotmRTS) | Port in Phase 4 or run via Java socket bridge. |
| `TiamatBot.jar` | `ai/competition/tiamat/Tiamat`, `ai/asymmetric/SSS/*` | **Found:** [`jr9Hernandez/TiamatBot`](https://github.com/jr9Hernandez/TiamatBot) | Port in Phase 4 or run via Java socket bridge. |
| `GRojoA3N.jar` | `ai/competition/GRojoA3N/*`, `ai/competition/rojobot/*`, `ai/CMAB/A3NMCTSNodeNoWait` | **Not found publicly** (only compiled JARs in MicroRTS mirrors) | **Revisit post-migration:** evaluate Java socket bridge vs. decompilation. |
| `Izanagi.jar` | `ai/competition/IzanagiBot/*`, `ai/competition/capivara/*`, `ai/CMAB/*` | **Partial / Not found:** `IzanagiBot` source not found publicly (base `CapivaraBot` at [`rubensolv/CapivaraBot`](https://github.com/rubensolv/CapivaraBot)) | **Revisit post-migration:** evaluate Java socket bridge vs. decompilation. |
