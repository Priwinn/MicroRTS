# Java quirk corrections

The ports in `rust/crates/microrts/src/ai` are **faithful** to the Java
reference, including documented bugs. This work adds separate corrected
variants without changing the faithful controllers.

## Naming and registry

- Faithful ports use the `<Name>Java` registry name; corrected variants use
  the unsuffixed `<Name>`. For example `AHTNAIJava` / `AHTNAI`,
  `UCTJava` / `UCT`, and `CoacAIJava` / `CoacAI`.
- The implementation types and scoped aliases keep their `Fixed` class names;
  the scoped forms are not canonical short names:
  - `"AHTNAI"` and `"ai.fixed.ahtn.AHTNAIFixed"`
  - `"CoacAI"` and `"ai.fixed.coac.CoacAIFixed"`
- Existing dotted Java-class aliases still select the faithful port. The old
  `*Fixed` short names are rejected.
- Corrected variants may intentionally produce different action streams and
  must not be added to the Java-exact standard matrix.

## Classification

| Class | Meaning | Action |
| --- | --- | --- |
| **Bug** | Contradicts the obvious intent, crashes, corrupts state, or makes a search/statistic invalid | correct in the unsuffixed variant |
| **Quirk** | Intentional-looking Java behavior that changes strategy but is not obviously wrong | preserve in the `*Java` port; document; usually do not change in the corrected variant |
| **Safety deviation** | Java NPE/OOB/`System.exit` that Rust already converts to `Result`/`None` | keep safety behavior |

## Catalog

| Family | Documented behavior | Class | Corrected variant |
| --- | --- | --- | --- |
| AHTN | `can-produce` looks up `p1` instead of `p2` in `firstMatch`/`allMatches` | Bug | `AHTNAI` |
| AHTN | `direction.firstMatch` returns null for variables | Bug | `AHTNAI` |
| AHTN | `!wait` uses `updatedTermCycle == -1` for operator-only nodes | Bug | `AHTNAI` |
| AHTN | `SimpleSqrtEvaluationFunction3` does integer HP division before `sqrt` | Bug | `AHTNAI` |
| MCTS | `UCT` allows `budget + 1` playouts (`nPlayouts > ITERATIONS_BUDGET`) | Bug (off-by-one) | `UCT` |
| MCTS | `UCT` treats a zero iteration budget as unlimited and can loop forever | Bug | `UCT` |
| MCTS | `UCTUnitActionsNode` uses `sqrt(log(parent/child))` instead of `sqrt(log(parent)/child)` | Bug (formula) | `UCTUnitActions` |
| MCTS | UCT scoring divides by a zero child visit count (NaN comparisons) | Bug (selection) | `UCT`, `UCTUnitActions` |
| MCTS | `MCTSNode.averageEvaluation` divides by zero visits | Bug (selection/statistics) | `UCT`, `UCTUnitActions`, `MLPSMCTS` |
| MCTS | BS1 `reset` only clears pre-game state; tree/statistics/beliefs remain | Bug | `BS1_NaiveMCTS` |
| MCTS | BS1 `getMostVisitedActionIdx` tie branch is unreachable and returns an index into the tie list | Bug | `BS1_NaiveMCTS` |
| MCTS | BS2 `reset` only clears pre-game state; last-observed/beliefs remain | Bug | `BS2_NaiveMCTS` |
| MCTS | BS3 `reset` only clears pre-game state; inference/beliefs remain | Bug | `BS3_NaiveMCTS` |
| MCTS | BS3 tie branch is unreachable and returns an index into the tie list | Bug | `BS3_NaiveMCTS` |
| MCTS | BS3 ignores a failed inferred-unit fog relocation and keeps a visible unit | Bug | `BS3_NaiveMCTS` |
| MCTS | BS3 bounded spiral can miss free fog cells | Bug | `BS3_NaiveMCTS` |
| MCTS | BS1/BS2/BS3 `addUnit` throws on duplicate believed positions | Safety deviation | `*Fixed` drop/duplicate safety |
| MCTS | BS2/BS3 `updateBelieveState` NPEs without pre-game analysis | Safety deviation | `*Fixed` baseline initialization |
| MCTS | MLPS ten-attempt sampler can omit a unit / miss legal joint actions | Bug (sampling) | `MLPSMCTS` |
| MCTS | MLPS `long` action codes wrap (Java `long` arithmetic) | Quirk | not corrected |
| MCTS | `UCTNode`/`DownsamplingUCTNode` mix `C` differently from FPU | Quirk (strategy) | not corrected |
| MCTS | `DownsamplingUCT` can draw duplicate actions from its generator | Quirk | not corrected |
| MCTS | MCTS constructors silently call `cycle()` until a player can act | Quirk | not corrected |
| Puppet | Choice-point stores collection position instead of enum ordinal | Bug | `PuppetNoPlan`, `PuppetSearchAB`, `PuppetSearchMCTS` |
| Puppet | `nextPlayerInSimultaneousNode` uses the wrong player after a move | Bug | `PuppetNoPlan`, `PuppetSearchAB`, `PuppetSearchMCTS` |
| Puppet | Clone is documented as broken | Bug | `PuppetNoPlan`, `PuppetSearchAB`, `PuppetSearchMCTS` |
| Puppet | Statistics divide by zero after reset | Bug (statistics) | `PuppetNoPlan`, `PuppetSearchAB`, `PuppetSearchMCTS` |
| Puppet | Flood-fill cache keeps stale distances | Bug | `PuppetNoPlan`, `PuppetSearchAB`, `PuppetSearchMCTS` |
| Minimax | ABCD simultaneous-node player bookkeeping | Bug | `ABCD`, `IDABCD` |
| Minimax | `IDRTMinimaxRandomized` silently runs non-randomized search | Bug | `IDRTMinimaxRandomized` |
| Abstraction | Rush build-position ignores terrain/occupied cells | Bug | `*Rush`, `*Defense`, `POWorkerRush` family |
| Abstraction | cRush shared-distance target bookkeeping | Bug | `CRush_V1`, `CRush_V2` |
| Coac | Build position ignores terrain/occupied cells | Bug | `CoacAI` |
| mayari | Move validation checks `b` instead of `a`; direction applied twice | Bug | `Mayari` |
| Droplet | Building scan visits positive offsets before negative ones | Bug | `Droplet` |
| Droplet | Failed build stores `(-1,0)` and blocks future builds | Bug | `Droplet` |
| Droplet | `Harvest.completed` ignores the return base while carrying | Bug | `Droplet` |
| Droplet | Blocked path + `nextInt(5)==4` aborts Harvest before adjacency check | Bug | `Droplet` |
| Droplet | Economy guide checks `height <= 16` twice | Bug | `Droplet` |
| Droplet | Guides are reset before every guided proposal | Bug | `Droplet` |
| Droplet | Guide index scans the max player's Barracks in min nodes | Bug | `Droplet` |
| Droplet | `Droplet.reset` retains tree/statistics | Bug | `Droplet` |
| Droplet | `GuidedGreedyNaiveMCTS.clone` loses a custom global strategy | Bug | `Droplet` |
| Droplet | Stale resource snapshot, all-worker scan, counter player mismatch | Quirk | preserved |
| Droplet | Unseeded Java `Random` fallback | Safety deviation | seeded `JavaRandom` |
| GRojoA3N | `build` counts produce actions by source type | Bug | `GuidedRojoA3N`, `GuidedA3NW`, `Rojo` |
| GRojoA3N | `build` charges Barracks cost for a Base | Bug | `GuidedRojoA3N`, `GuidedA3NW`, `Rojo` |
| GRojoA3N | `lessHealthy`/`mostHealthy` compare max HP instead of current HP | Bug | `GuidedRojoA3N`, `GuidedA3NW`, `Rojo` |
| GRojoA3N | `GuidedA3NW.reset` drops the fixed script configuration | Bug | `GuidedA3NW` |
| GRojoA3N | `GuidedA3NW.clone` is unusable (no UTT/behavior/scripts) | Bug | `GuidedA3NW` |
| GRojoA3N | Interrupted search reuses a tree rooted at an older state | Bug | `GuidedRojoA3N`, `GuidedA3NW` |
| GRojoA3N | `GuidedRojoA3N.reset` keeps the old tree/statistics | Bug | `GuidedRojoA3N` |
| GRojoA3N | `getParameters` reports iterations as PlayoutLookahead | Bug | `GuidedRojoA3N` |
| GRojoA3N | Null-UTT constructor NPE | Safety deviation | error `Result` |
| GRojoA3N | Shared script state across frames/nodes, inverted `getUnitByIdFree`, odd `MoveAway` targets | Quirk | preserved |
| Izanagi | `reset` only clears `started`, retaining the stale base AI/search | Bug | `Izanagi` |
| Izanagi | Invalid script ids abort construction; an empty result leaves no usable portfolio | Bug / safety | `Izanagi` fallback |
| Izanagi | Timed-out/empty seed search can NPE | Safety deviation | port error/fallback |
| Izanagi | Omitted units get no explicit action | Quirk | fixed fills `TYPE_NONE` |
| Izanagi | CMAB UCB1 divides by zero visits/bound; root can return an unvisited child | Bug | `Izanagi`, `MixedBot` |
| Izanagi | `0/0` statistics print `NaN`/`inf` | Quirk (reporting) | fixed statistics |
| Izanagi | `getBestActionSoFar` before the first `getAction` returns empty | Bug | `Izanagi` |
| Izanagi | Outer budgets never reach the inner search; `PlayoutLookahead` reports iterations | Bug / reporting | `Izanagi` |
| MixedBot | HP bucketing divides by zero for workers when `knob > maxHP` | Safety deviation | `MixedBot` safe formula |
| MixedBot | Reduced-state visibility uses the enemy's sight radius | Bug | `MixedBot` |
| MixedBot | Dynamic weights count both players' attack units | Bug | `MixedBot` |
| MixedBot | Merge starts from empty reservations and can emit duplicate/illegal actions | Bug / bookkeeping | `MixedBot` |
| MixedBot | Reset leaves the pre-analysis flag set | Quirk | fixed clears it |
| MixedBot | First `getBestActionSoFar` returns an empty action | Bug | `MixedBot` |
| MixedBot | Budget set before lazy construction is ignored; `setTimeBudget` is not forwarded | Bug | `MixedBot` |
| MixedBot | SSS zero playout counts divide by zero; omitted units stay unmentioned | Quirk / safety | fixed guards and `TYPE_NONE` fill |
| Tiamat | SSS `clone_empty` produces an empty portfolio | Bug | `Tiamat` |
| Tiamat | Outer budget not forwarded to the inner SSS | Bug | `Tiamat` |
| Tiamat | Reset keeps the old base AI | Quirk | fixed drops it |
| Tiamat | Direct `startNewComputation`/`getBestActionSoFar` before init errors | Bug | `Tiamat` |
| Tiamat | `PlayoutLookahead` reports the outer iteration budget | Bug / reporting | `Tiamat` |
| Tiamat | Empty portfolio falls through to script indexing | Safety deviation | fixed guards |
| Tiamat | Zero playout counts / empty groups are not guarded | Safety deviation | fixed guards |
| ML | `CalibratedNaiveBayes.save` closes `</SimpleNaiveBayes>` | Bug | `CalibratedNaiveBayesFixed` |
| ML | CPD `Xvalues`/`Yvalues` names are swapped relative to their axes; swapped XML silently mispredicts | Quirk + latent bug | `DiscreteCPD::new_label_feature`, fixed-model validation |
| ML | Feature-selection CV builds `X_reduced_l` but scores the original `X_l` | Bug | `CalibratedNaiveBayesFixed`, `ActionInterdependenceModelFixed` |
| ML | CV/feature selection leave the caller trained on the last fold/candidate | Bug (side effect) | fixed CV helpers |
| ML | `clearTraining` leaves stale `prior_distribution` / `selectedFeatures` | Bug | fixed models |
| ML | Zero legal mass divides by zero and yields NaN predictions | Bug | fixed models (`BayesianModelDistribution` filters legal mass) |
| ML | Out-of-range `addObservation` panics (Java AIOOBE) | Safety deviation | `try_add_labeled_observation` |
| ML | CV uses unseeded `Random` with independent fold draws | Quirk / safety | seeded `assign_folds` in fixed models |
| ML | Calibration shuffle is ineffective (shuffles data but iterates unshuffled indexes) | Quirk (dead code) | omitted in faithful and fixed |
| ML | Additive `train`, fresh-untrained `clone`, uniform out-of-range fallback, `HashMap` save order | Quirk (intentional) | preserved |
| ML | Zero-probability observed action calls `System.exit(1)` | Safety deviation | faithful already returns `Result` |

## AHTN corrected variant

`AHTNAI` (`ai.fixed.ahtn.AHTNAIFixed`) with `AHTNFixes` flags:

- `can_produce_parameters`
- `direction_first_match`
- `wait_operator_cycle`
- `float_hit_point_evaluation`

The corrected evaluator is `SimpleSqrtEvaluationFunction3`; faithful
evaluators and `AHTNAIJava` are unchanged. Tests:
`rust/crates/microrts/tests/ai_ahtn_fixed.rs`.

## MCTS corrected variants

- `UCT` (`ai.fixed.mcts.UCTFixed`)
- `UCTUnitActions` (`ai.fixed.mcts.UCTUnitActionsFixed`)
- `BS1_NaiveMCTS` (`ai.fixed.mcts.BS1_NaiveMCTSFixed`)
- `BS2_NaiveMCTS` (`ai.fixed.mcts.BS2_NaiveMCTSFixed`)
- `BS3_NaiveMCTS` (`ai.fixed.mcts.BS3_NaiveMCTSFixed`)
- `MLPSMCTS` (`ai.fixed.mcts.MLPSMCTSFixed`)

Shared flags: `MctsFixes::{FAITHFUL, ALL}`. Source:
`rust/crates/microrts/src/ai/mcts/{uct,believestatemcts,mlps,node,mod}.rs`.
Tests: `rust/crates/microrts/tests/ai_mcts_fixed.rs`.

## Puppet/minimax corrected variants

Puppet:

- `PuppetNoPlan` (`ai.fixed.puppet.PuppetNoPlanFixed`)
- `PuppetSearchAB` (`ai.fixed.puppet.PuppetSearchABFixed`)
- `PuppetSearchMCTS` (`ai.fixed.puppet.PuppetSearchMCTSFixed`)
- `FixedChoicePointScript` / `choice_combinations_by_id`

Minimax:

- `ABCD` (`ai.fixed.minimax.ABCDFixed`)
- `IDABCD` (`ai.fixed.minimax.IDABCDFixed`)
- `IDRTMinimaxRandomized` (`ai.fixed.minimax.IDRTMinimaxRandomizedFixed`)

Tests: `rust/crates/microrts/tests/ai_fixed_puppet_minimax.rs` plus inline
`fixed_tests` modules.

## Abstraction/Coac/mayari corrected variants

- `WorkerRush`, `LightRush`, `HeavyRush`, `RangedRush`
- `WorkerDefense`, `LightDefense`, `HeavyDefense`, `RangedDefense`
- `POWorkerRush`, `POLightRush`, `POHeavyRush`, `PORangedRush`
- `WorkerRushPlusPlus`, `CRush_V1`, `CRush_V2`
- `CoacAI` (`ai.fixed.coac.CoacAIFixed`)
- `Mayari` (`ai.fixed.mayari.MayariFixed`)

Tests: `rust/crates/microrts/tests/ai_fixed_variants.rs` plus inline tests in
`coac.rs` and `mayari.rs`.

## Droplet/GRojoA3N corrected variants

- `Droplet` (`ai.fixed.droplet.DropletFixed`), flags `DropletFixes`
- `GuidedRojoA3N` (`ai.fixed.grojoa3n.GuidedRojoA3NFixed`)
- `GuidedA3NW` (`ai.fixed.grojoa3n.GuidedA3NWFixed`)
- `Rojo` (`ai.fixed.grojoa3n.RojoFixed`), flags `GrojoFixes`

Tests: `rust/crates/microrts/tests/ai_fixed_droplet_grojo.rs`.

## ML corrected models

- `CalibratedNaiveBayesFixed`
- `ActionInterdependenceModelFixed`
- `BayesianModelByUnitTypeWithDefaultModelFixed`
- `BayesianModelDistribution` (legal-mass-filtering adapter for `InformedNaiveMCTS`)
- `DiscreteCPD::new_label_feature`, `try_add_labeled_observation`,
  `label_distribution(_laplace)`, `validate_orientation`

ML models are not exposed as standalone registry AIs, so no registry names
were added. Tests: `rust/crates/microrts/tests/ai_machinelearning_fixed.rs`.
Audit detail: `docs/ai/correctness/ML_QUIRK_CORRECTIONS.md`.

## Izanagi/MixedBot/Tiamat corrected variants

- `Izanagi` (`ai.fixed.izanagi.IzanagiFixed`)
- `MixedBot` (`ai.fixed.mixedbot.MixedBotFixed`)
- `Tiamat` (`ai.fixed.tiamat.TiamatFixed`)

Shared fixes: CMAB edge handling (`CmabQuirks`), safe HP bucketing
(`AdaptableStratState`), safe SSS portfolio handling. Tests:
`rust/crates/microrts/tests/ai_bots_fixed.rs`.

## Final validation

- `cargo test --release`: all suites pass, including the new `*Fixed` suites.
- `cargo fmt --all -- --check` and `cargo clippy --all-targets -- -D warnings`:
  clean.
- `rust/scripts/ai_equivalence.ps1 -Mode standard`: **252/252 exact, 0
  failures, 0 known gaps** (8m10s). The faithful controllers are unchanged and
  the `*Fixed` variants are not part of the matrix.

## Validation policy

Each corrected variant needs:

- a unit test that demonstrates the corrected behavior,
- a legality/smoke test on 8x8,
- a note in the module docs explaining the deviation from Java,
- no change to the faithful controller's tests or action streams.
