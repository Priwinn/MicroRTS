# Java quirk corrections

The ports in `rust/crates/microrts/src/ai` are **faithful** to the Java
reference, including documented bugs. This work adds separate corrected
variants without changing the faithful controllers.

## Naming and registry

- Corrected types use a `Fixed` suffix, for example `AHTNAIFixed`,
  `UCTFixed`, `PuppetNoPlanFixed`, `CoacAIFixed`.
- Registry names expose both the short and a scoped name:
  - `"AHTNAIFixed"` and `"ai.fixed.ahtn.AHTNAIFixed"`
  - `"CoacAIFixed"` and `"ai.fixed.coac.CoacAIFixed"`
- The faithful type remains the default. Existing Java-class aliases are
  unchanged.
- Corrected variants may intentionally produce different action streams and
  must not be added to the Java-exact standard matrix.

## Classification

| Class | Meaning | Action |
| --- | --- | --- |
| **Bug** | Contradicts the obvious intent, crashes, corrupts state, or makes a search/statistic invalid | correct in `*Fixed` |
| **Quirk** | Intentional-looking Java behavior that changes strategy but is not obviously wrong | preserve in faithful port; document; usually do not change in `*Fixed` |
| **Safety deviation** | Java NPE/OOB/`System.exit` that Rust already converts to `Result`/`None` | keep safety behavior |

## Catalog

| Family | Documented behavior | Class | Corrected variant |
| --- | --- | --- | --- |
| AHTN | `can-produce` looks up `p1` instead of `p2` in `firstMatch`/`allMatches` | Bug | `AHTNAIFixed` |
| AHTN | `direction.firstMatch` returns null for variables | Bug | `AHTNAIFixed` |
| AHTN | `!wait` uses `updatedTermCycle == -1` for operator-only nodes | Bug | `AHTNAIFixed` |
| AHTN | `SimpleSqrtEvaluationFunction3` does integer HP division before `sqrt` | Bug | `AHTNAIFixed` |
| MCTS | `UCT` allows `budget + 1` playouts (`nPlayouts > ITERATIONS_BUDGET`) | Bug (off-by-one) | `UCTFixed` |
| MCTS | `UCT` treats a zero iteration budget as unlimited and can loop forever | Bug | `UCTFixed` |
| MCTS | `UCTUnitActionsNode` uses `sqrt(log(parent/child))` instead of `sqrt(log(parent)/child)` | Bug (formula) | `UCTUnitActionsFixed` |
| MCTS | UCT scoring divides by a zero child visit count (NaN comparisons) | Bug (selection) | `UCTFixed`, `UCTUnitActionsFixed` |
| MCTS | `MCTSNode.averageEvaluation` divides by zero visits | Bug (selection/statistics) | `UCTFixed`, `UCTUnitActionsFixed`, `MLPSMCTSFixed` |
| MCTS | BS1 `reset` only clears pre-game state; tree/statistics/beliefs remain | Bug | `BS1_NaiveMCTSFixed` |
| MCTS | BS1 `getMostVisitedActionIdx` tie branch is unreachable and returns an index into the tie list | Bug | `BS1_NaiveMCTSFixed` |
| MCTS | BS2 `reset` only clears pre-game state; last-observed/beliefs remain | Bug | `BS2_NaiveMCTSFixed` |
| MCTS | BS3 `reset` only clears pre-game state; inference/beliefs remain | Bug | `BS3_NaiveMCTSFixed` |
| MCTS | BS3 tie branch is unreachable and returns an index into the tie list | Bug | `BS3_NaiveMCTSFixed` |
| MCTS | BS3 ignores a failed inferred-unit fog relocation and keeps a visible unit | Bug | `BS3_NaiveMCTSFixed` |
| MCTS | BS3 bounded spiral can miss free fog cells | Bug | `BS3_NaiveMCTSFixed` |
| MCTS | BS1/BS2/BS3 `addUnit` throws on duplicate believed positions | Safety deviation | `*Fixed` drop/duplicate safety |
| MCTS | BS2/BS3 `updateBelieveState` NPEs without pre-game analysis | Safety deviation | `*Fixed` baseline initialization |
| MCTS | MLPS ten-attempt sampler can omit a unit / miss legal joint actions | Bug (sampling) | `MLPSMCTSFixed` |
| MCTS | MLPS `long` action codes wrap (Java `long` arithmetic) | Quirk | not corrected |
| MCTS | `UCTNode`/`DownsamplingUCTNode` mix `C` differently from FPU | Quirk (strategy) | not corrected |
| MCTS | `DownsamplingUCT` can draw duplicate actions from its generator | Quirk | not corrected |
| MCTS | MCTS constructors silently call `cycle()` until a player can act | Quirk | not corrected |
| Puppet | Choice-point stores collection position instead of enum ordinal | Bug | pending |
| Puppet | `nextPlayerInSimultaneousNode` uses the wrong player after a move | Bug | pending |
| Puppet | Clone is documented as broken | Bug | pending |
| Puppet | Statistics divide by zero after reset | Bug (statistics) | pending |
| Puppet | Flood-fill cache keeps stale distances | Bug | pending |
| Minimax | ABCD simultaneous-node player bookkeeping | Bug | pending |
| Minimax | `IDRTMinimaxRandomized` silently runs non-randomized search | Bug | pending |
| Abstraction | Rush build-position ignores terrain/occupied cells | Bug | pending |
| Abstraction | cRush shared-distance target bookkeeping | Bug | pending |
| Coac | Build position ignores terrain/occupied cells | Bug | pending |
| mayari | Move validation checks `b` instead of `a`; direction applied twice | Bug | pending |
| Droplet | Building scan order, failed-build `-1`, stale base, `m==4` harvest abort | pending audit | pending |
| GRojoA3N | Produced-type check uses source type; Barracks cost charged for Base | pending audit | pending |
| Izanagi | Portfolio null fallback and CMAB edge cases | pending audit | pending |
| MixedBot/Tiamat | HP bucketing divide-by-zero, budget forwarding, empty portfolio clone | pending audit | pending |
| ML | CalibratedNaiveBayes closing tag, CPD dimensions, calibration shuffle, cross-validation reduction | pending audit | pending |

## AHTN corrected variant

`AHTNAIFixed` (`ai.fixed.ahtn.AHTNAIFixed`) with `AHTNFixes` flags:

- `can_produce_parameters`
- `direction_first_match`
- `wait_operator_cycle`
- `float_hit_point_evaluation`

The fixed evaluator is `SimpleSqrtEvaluationFunction3Fixed`; faithful
evaluators and the default `AHTNAI` are unchanged. Tests:
`rust/crates/microrts/tests/ai_ahtn_fixed.rs`.

## MCTS corrected variants

- `UCTFixed` (`ai.fixed.mcts.UCTFixed`)
- `UCTUnitActionsFixed` (`ai.fixed.mcts.UCTUnitActionsFixed`)
- `BS1_NaiveMCTSFixed` (`ai.fixed.mcts.BS1_NaiveMCTSFixed`)
- `BS2_NaiveMCTSFixed` (`ai.fixed.mcts.BS2_NaiveMCTSFixed`)
- `BS3_NaiveMCTSFixed` (`ai.fixed.mcts.BS3_NaiveMCTSFixed`)
- `MLPSMCTSFixed` (`ai.fixed.mcts.MLPSMCTSFixed`)

Shared flags: `MctsFixes::{FAITHFUL, ALL}`. Source:
`rust/crates/microrts/src/ai/mcts/{uct,believestatemcts,mlps,node,mod}.rs`.
Tests: `rust/crates/microrts/tests/ai_mcts_fixed.rs`.

## Validation policy

Each corrected variant needs:

- a unit test that demonstrates the corrected behavior,
- a legality/smoke test on 8x8,
- a note in the module docs explaining the deviation from Java,
- no change to the faithful controller's tests or action streams.
