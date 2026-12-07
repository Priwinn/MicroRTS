# Rust core: equivalence contract and evidence

This document records how the Rust port in `rust/` is verified against the
frozen Java reference, which semantic traps are covered by which tests, and
which divergences are deliberate.

The Java implementation in `src/rts` (and `src/rts/units`) is the oracle. The
Rust port must reproduce iteration order, unit IDs, action ordering, resource
reservation quirks, observations, masks, rewards and serialization semantics;
it is not a redesigned game.

## Verification commands

From the repository root:

```powershell
# Rust test suite (release mode; the trace corpus needs it)
cargo test --manifest-path rust/Cargo.toml --workspace --release

# Java oracle test suite
ant test

# Replay all 280 traces and compare every recorded snapshot
cargo run --manifest-path rust/Cargo.toml -p microrts-cli --release -- `
  verify --traces data/traces --maps maps

# Deterministic cross-play digest (same command exists in Java)
java -cp "tools/reference/classes;bin;lib/*" MatchDump `
  maps/melee14x12Mixed18.xml 2000 first
cargo run --manifest-path rust/Cargo.toml -p microrts-cli --release -- `
  run --map maps/melee14x12Mixed18.xml --max-cycles 2000 --policy first --digest
```

The last two commands print the same `DIGEST ...` line, including unit order,
IDs, positions, HP, carried resources and player resources.

## Results

| Check | Result |
|---|---|
| XML maps loaded | 140/140 |
| Map XML round-trips | 140/140 |
| Default UTT XML round-trip | pass |
| Traces loaded | 280/280 |
| Trace XML round-trips | 280/280 |
| Trace replay with exact snapshots | 280/280 |
| `PlayerActionGenerator` golden cases | 8/8 (size, choices, first 200 actions, mixed-radix indices) |
| Observation/mask/vector fixture | 3 maps, both players, full and partial |
| Reward functions | 4 traces, every function compared bit-for-bit (`f64` bits) |
| Conflict policies | 12 cases: policies 1/2/3, seeds 0/1000/12345/999999 |
| `java.util.Random` | 5 seeds, `nextInt`, `nextInt(2)`, `nextInt(7)`, `nextInt(1000)` |
| JSON UTT quirks | `utts/TestUnitTypeTable.json` matches Java field-for-field |
| Deterministic matches | 7 maps × 2000 cycles, `greedy` and `first` policies, identical digests |
| Game over | `melee14x12Mixed18` ends at cycle 365 with winner 1 in both engines |
| Typed semantic traps | 9 focused tests in `tests/semantics.rs` |

Snapshot equality includes map size, terrain, unit count and order, per-unit
`(ID, type, player, x, y, HP, carried resources)`, player order and resources,
and the `issueSafe` boolean result for every trace entry.

## Semantic trap coverage

| # | Java behavior | Rust evidence |
|---:|---|---|
| 1 | `unitActions` is a `LinkedHashMap` | `IndexMap` in `GameState`; trace replay, conflict fixture, `GameState::to_xml` order |
| 2 | JVM-global `Unit.next_ID` | `unit_id_allocation_matches_java_next_id_rules`; all trace replays |
| 3 | `issue` cancellation rules and policies | `move_conflict_policies_match_java_fixture` (all three policies, both RNG branches) |
| 4 | `cycle` snapshots due assignments | 280 trace replays; `first`-policy combat digests (deaths while other actions are pending) |
| 5 | Asymmetric `ResourceUsage.consistentWith` | Generator fixture (resource pruning), conflict fixture, trace replay |
| 6 | `UnitAction.resourceUsage` cache | Generator fixture, trace replay; cache is per-action like Java |
| 7 | `getUnitActions` ordering | `player_action_generator_matches_java_fixture` asserts full vectors and order |
| 8 | Type-specific `UnitAction.equals` | `unit_action_equality_is_type_specific`; generator `getActionIndex` fixture |
| 9 | `getAllFree` `[width][height]` orientation | `get_all_free_uses_java_orientation_for_non_square_maps` on a 9x8 map |
| 10 | `compressTerrain` drops a final run of one | `compress_terrain_drops_a_final_run_of_one_like_java` |
| 11 | Linear `getUnitAt`/neighbor scans | Ported as linear scans on purpose; semantics exercised by every action/generator test |
| 12 | Partially observable state filtering | `observations_masks_and_vector_actions_match_java_fixture` (units, observability raster, 8 planes) |
| 13 | `Game` episode loop order | CLI `first`/`greedy` digests match Java for 7 maps; `first_policy_reaches_the_same_game_over_as_java` |
| 14 | Static RNGs for v3 damage and random conflicts | `java_random_sequences_match_the_jdk`; conflict fixture seeds 12345/999999 hit both branches |
| 15 | JSON UTT field quirks | `json_utt_matches_java_quirks` |
| 16 | `winner`/`gameover`/`equivalents` definitions | `winner_and_gameover_ignore_neutral_units`, `equivalents_ignores_ids_and_carried_resources_but_not_positions` |
| 17 | `cloneChangingUTT` only resets full-HP units | `clone_changing_utt_only_updates_full_hp_units` (Heavy 4 HP → 8 HP in UTT v2) |
| 18 | `PlayerAction.integrityCheck` checks players only | `player_action_integrity_checks_player_ownership_only` (duplicates accepted) |
| 19 | Mixed-radix `getActionIndex` | `player_action_generator_matches_java_fixture` |
| 20 | Java XML writer shapes | Map/trace XML round-trips; tags and attribute names match Java. Whitespace is semantic rather than byte-compatible. |
| 21 | `fillWithNones(..., 1)` | `fill_with_nones_uses_pgs_order_and_skips_assigned_units` |

## Fixtures and generators

Java tools live in `tools/reference` (build output in
`tools/reference/classes` is ignored):

| Tool | Fixture | Command |
|---|---|---|
| `ActionGeneratorDump` | `rust/crates/microrts-core/tests/fixtures/action_generator.txt` | `java ActionGeneratorDump <map> <player> 10 200` |
| `StateDump` | `.../fixtures/state_dump.txt` | `java StateDump <map>` |
| `RewardDump` | `rust/crates/microrts-io/tests/fixtures/rewards.txt` | `java RewardDump <trace.zip> <map.xml>` |
| `ConflictDump` | `.../fixtures/conflicts.txt` | `java ConflictDump` |
| `RandomDump` | `.../fixtures/random.txt` | `java RandomDump` |
| `UttJsonDump` | `.../fixtures/utt_json.txt` | `java UttJsonDump utts/TestUnitTypeTable.json` |
| `MatchDump` | CLI integration test constants | `java MatchDump <map> <cycles> <passive\|greedy\|first>` |
| `BenchmarkJava` | `docs/benchmarks.md` | `java BenchmarkJava <map> <cycles> <warmup> <policy> 0 <iterations> <maxActions>` |

Compile the tools with:

```powershell
javac -cp "bin;lib/*" -d tools/reference/classes tools/reference/*.java
```

## Deliberate divergences

These are the only known differences; none changes a verified game outcome.

1. **IDs are per state, not JVM-global.** Java's `Unit.next_ID` persists across
   episodes in one JVM. Rust allocates from `max(ID)+1` per map and exposes
   `reserve_ids_through` for callers that need to emulate a long-lived JVM.
   Trace replay consumes this mapping correctly.
2. **RNGs are explicit.** `JavaRandom` is owned by `GameState`
   (`with_seeds(damage, conflict)`) instead of two static `Random` fields.
   Java's `RandomAI` creates a fresh time-seeded `Random` per decision, so Java
   random play is not reproducible anyway; Rust offers seeded random play as a
   strict improvement.
3. **No process exit on inconsistent input.** Java's `issueSafe` calls
   `System.exit(1)` for null units. Rust asserts on inconsistent inputs and
   returns typed errors from parsing; `issue` remains permissive like Java.
4. **Partial observability deep-copies.** Java shares unit and assignment
   objects between the full and partial state. Rust owns its units, so mutating
   a partial view cannot corrupt the full state. Filtering, observation planes
   and observable cells are verified identical.
5. **Observation buffer API.** `GameState::fill_vector_observation(player,
   &mut ObservationBuffer)` reuses storage like Java's cached
   `vectorObservation`; `get_vector_observation` keeps the nested `Vec` API and
   is verified against the same fixture.
6. **Scope.** The port covers the headless environment (`src/rts` +
   `src/rts/units`). The AI zoo, Swing GUI, network wrappers and the Java `Game`
   class are replaced by CLI policies and a headless runner, not ported.
7. **Error text and panic behavior** are not byte-compatible with Java stack
   traces; only observable simulation outcomes are contractual.
